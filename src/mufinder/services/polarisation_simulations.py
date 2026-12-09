"""Polarisation simulations of stored magnetic-field results.

A simulation combines the field results of one or more *sources*: the
Magnetic Fields page and each saved magnetic-field workspace hold at most one
field result (:mod:`mufinder.services.magnetic_field_results`), computed at
one muon site and its symmetry equivalents. :func:`field_sources` lists the
sources a project has, and :func:`run_polarisation_simulation` simulates a
weighted selection of them with
:func:`~mufinder.science.polarisation_simulation.simulate_polarisation`. A
source's weight is shared equally by the equivalent positions it holds.

:func:`run_polarisation_simulation` is two steps, for callers that run the
simulation on a worker thread: :func:`prepare_polarisation_simulation` reads
everything the simulation needs from the project into a
:class:`PolarisationSimulationRequest`, and
:func:`run_prepared_polarisation_simulation` simulates the request, which
holds its own copy of the fields, without reading the project, so the project can change, or the run be abandoned,
while it computes.

Each simulation is a ``muon_polarisation`` record whose ``data["owner"]`` is
:func:`simulation_owner` of its id, so
:func:`~mufinder.services.magnetic_field_results.polarisation_result` reads its
static trace. The record also holds the title, the settings, the sources with
the id of the field record each was computed from, the dynamic trace and the
site source, which is :data:`UEP_SITE_SOURCE` when any source was computed at
an unrelaxed UEP site.

Recalculating or removing a source's fields replaces or deletes its field
record. The simulation is then stale (:func:`stale_sources`): it is kept,
and can be recalculated once every source has fields again.

Each source also records the calculation-method version of its fields when the
simulation ran, in ``calculation_version``. The stored traces came from those
fields whatever has happened to them since, so :func:`older_method_sources`
reads this version and not the current field record: a simulation of older
fields stays marked after the fields are recalculated, until it is run again.
A source's ``plate_method_version`` does the same for a plate from a photo; a
simulation from before it existed decides from the sample in the source's saved
form, so only one that used such a plate is marked. A source's
``translation_method_version`` does the same for the translations of a ``q != 0`` order; a
simulation from before it existed decides from the field record it ran from, with its owner's
magnetic structure for a distribution, and if that record has been replaced the simulation is
stale, which says it needs running again.
A source's ``host_moment_method_version`` does the same for the atom a moment typed on the Host
Structure page sits on; a simulation from before it existed decides from the spin record its
owner's model is built from, as a field record without it does.
A source with no calculation version recorded counts as older.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime
import math
import re
from typing import Any
from uuid import UUID, uuid4

import numpy as np

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    MAGNETIC_FIELD_ROW_OWNER_PREFIX,
    ProvenanceRecord,
    Result,
    Structure,
    magnetic_field_row_owner,
)
from mufinder.domain.text import plural
from mufinder.persistence.codec import float_triplet_or_none, uuid_or_none
from mufinder.science.magnetic_fields import (
    distribution_has_samples,
    MagneticFieldDistributionResult,
    MagneticFieldResult,
)
from mufinder.science.nuclear_relaxation import cached_nuclear_width_tensors
from mufinder.science.polarisation import (
    FieldResult,
    PolarisationCancelledError as PolarisationCancelledError,
    PolarisationError,
    _check_stop,
    calculate_spectrum,
    expand_grouped_field_results,
    stored_applied_field_T,
    stored_applied_magnitudes_T,
    strip_applied_field,
)
from mufinder.science.polarisation_simulation import (
    DEFAULT_PADDING_FACTOR,
    PolarisationSettings,
    PolarisationSimulation,
    StoredAppliedFieldSummary,
    grain_field_isotropy_warning,
    resolve_applied_field_T,
    simulate_polarisation,
    summarize_stored_applied_magnitudes_T,
)
from mufinder.services.magnetic_field_results import (
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    MAGNETIC_FIELD_RESULT_TYPE,
    MUON_POLARISATION_RESULT_TYPE,
    SIMULATION_OWNER_PREFIX,
    UEP_SITE_SOURCE,
    UNRELAXED_RESULTS_NOTE,
    canonical_magnetic_field_owner,
    field_result_site_source,
    is_unrelaxed_site_source,
    magnetic_field_result,
    HOST_MOMENT_METHOD_VERSION_KEY,
    PLATE_METHOD_VERSION_KEY,
    SPHERE_METHOD_VERSION_KEY,
    TRANSLATION_METHOD_NOT_USED,
    TRANSLATION_METHOD_VERSION_KEY,
    field_result_uses_older_method,
    magnetic_field_owner_form,
    magnetic_field_owner_model,
    owner_host_moments_moved,
    recorded_host_moment_method_version,
    recorded_plate_method_version,
    recorded_sphere_method_version,
    recorded_translation_method_version,
)
from mufinder.services.magnetic_field_sites import site_source_job_ids
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.study_findings import (
    FINGERPRINT_KEY,
    SUBJECT_KEY,
    input_fingerprint,
    record_finding,
)
from mufinder.services.tabular_export import (
    ExportProvenance,
    TableColumn,
    TableExport,
    TableSection,
)

#: Title of the Magnetic Fields page as a source.
MAGNETIC_FIELD_PAGE_TITLE = "Magnetic Fields"
# Regex stripping trailing " copy" or " copy N" suffixes when duplicating simulation titles.
_COPY_SUFFIX_RE = re.compile(r" copy( \d+)?$", re.IGNORECASE)
# Said of a simulation while a field result it needs is missing, when Recalculate would fail.
_UNTIL_FIELDS_EXIST = "It cannot be recalculated until the removed fields exist again."
# Oscillation-detection thresholds for recommended_initial_time_limit_us.
_INITIAL_ZOOM_PERIODS = 20.0
_INITIAL_ZOOM_MAX_FRACTION = 0.8
_INITIAL_ZOOM_MIN_SPAN = 0.02
_INITIAL_ZOOM_MIN_PEAK_RATIO = 0.10
_INITIAL_ZOOM_MAX_VALLEY_RATIO = 0.50
_INITIAL_ZOOM_MIN_Q = 1.5

# The keys each kind of field entry needs to be decoded.
_FIELD_KEYS = {
    "commensurate": frozenset({"muon_position", "dipolar_T", "lorentz_T", "contact_T", "demag_T"}),
    "distribution": frozenset(),
}
# How each kind of field record decodes its entries.
_FIELD_KINDS = {
    "commensurate": MagneticFieldResult.from_json,
    "distribution": MagneticFieldDistributionResult.from_json,
}


@dataclass(frozen=True, slots=True)
class FieldSource:
    """A stored field result a simulation can use.

    ``owner`` is a durable magnetic-field row owner, :data:`MAGNETIC_FIELD_PAGE_OWNER`,
    or a legacy workspace id, and ``record_id`` the field record's id, which
    changes whenever the fields are recalculated. ``kind`` is
    ``"commensurate"`` or ``"distribution"``. ``applied_T`` is the applied field
    the results carry, ``None`` when they disagree.
    """

    owner: str
    record_id: str
    title: str
    kind: str
    site_labels: tuple[str, ...]
    site_source: str | None
    applied_T: tuple[float, float, float] | None
    applied_magnitudes_T: tuple[float, ...] = ()
    row_id: UUID | None = None
    site_text: str = ""
    magnetic_structure_name: str = ""
    sample_name: str = ""
    field_summary: str = ""
    has_warning: bool = False
    muon_positions: tuple[tuple[float, float, float], ...] = ()

    @property
    def estimate(self) -> bool:
        return is_unrelaxed_site_source(self.site_source)

    @property
    def label(self) -> str:
        count = len(self.site_labels)
        site = self.site_labels[0] if self.site_labels else "-"
        kind = "distribution" if self.kind == "distribution" else "field"
        noun = f"{kind}s" if count != 1 else kind
        text = (
            f"{self.title} · {count} {noun} at {site}"
            if count == 1
            else f"{self.title} · {count} {noun} ({site}, …)"
        )
        return f"{text} (unrelaxed estimate)" if self.estimate else text


@dataclass(frozen=True, slots=True)
class SimulationSource:
    """One source of a simulation, with its weight and the field record it used.

    ``calculation_version`` is the method version of those fields when the
    simulation ran, ``None`` when they had none.
    """

    owner: str
    record_id: str
    title: str
    weight: float = 1.0
    calculation_version: object = None
    plate_method_version: object = None
    translation_method_version: object = None
    host_moment_method_version: object = None
    sphere_method_version: object = None

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "owner": self.owner,
            "record_id": self.record_id,
            "title": self.title,
            "weight": float(self.weight),
        }
        if self.calculation_version is not None:
            payload[CALCULATION_VERSION_KEY] = self.calculation_version
        if self.plate_method_version is not None:
            payload[PLATE_METHOD_VERSION_KEY] = self.plate_method_version
        if self.translation_method_version is not None:
            payload[TRANSLATION_METHOD_VERSION_KEY] = self.translation_method_version
        if self.host_moment_method_version is not None:
            payload[HOST_MOMENT_METHOD_VERSION_KEY] = self.host_moment_method_version
        if self.sphere_method_version is not None:
            payload[SPHERE_METHOD_VERSION_KEY] = self.sphere_method_version
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> SimulationSource:
        return cls(
            owner=str(payload["owner"]),
            record_id=str(payload["record_id"]),
            title=str(payload.get("title", "")),
            weight=float(payload.get("weight", 1.0)),
            calculation_version=payload.get(CALCULATION_VERSION_KEY),
            plate_method_version=payload.get(PLATE_METHOD_VERSION_KEY),
            translation_method_version=payload.get(TRANSLATION_METHOD_VERSION_KEY),
            host_moment_method_version=payload.get(HOST_MOMENT_METHOD_VERSION_KEY),
            sphere_method_version=payload.get(SPHERE_METHOD_VERSION_KEY),
        )


@dataclass(frozen=True, slots=True)
class PolarisationSimulationRecord:
    """A stored simulation: what was asked for and what it gave."""

    simulation_id: str
    title: str
    settings: PolarisationSettings
    sources: tuple[SimulationSource, ...]
    simulation: PolarisationSimulation
    site_source: str | None = None
    created_at: datetime | None = field(default=None, compare=False)
    host_structure_id: UUID | None = None

    @property
    def owner(self) -> str:
        return simulation_owner(self.simulation_id)

    @property
    def estimate(self) -> bool:
        return is_unrelaxed_site_source(self.site_source)


@dataclass(frozen=True, slots=True)
class SimulationSummary:
    """What a stored simulation was asked for, without its traces.

    ``result_id`` is the id of the stored record, which changes whenever the
    simulation is stored with different data, so a reader can keep a decoded
    simulation until its record changes.
    """

    simulation_id: str
    title: str
    settings: PolarisationSettings
    sources: tuple[SimulationSource, ...]
    site_source: str | None = None
    result_id: str = ""
    host_structure_id: UUID | None = None

    @property
    def estimate(self) -> bool:
        return is_unrelaxed_site_source(self.site_source)


@dataclass(frozen=True, slots=True)
class PolarisationSimulationRequest:
    """What one simulation reads, taken from the project when it was asked for.

    ``sources`` name the field record each source is simulated from;
    ``field_results`` and ``site_sources`` hold each record's decoded fields
    and site source, in the same order, so the request shares no data with
    the project. ``lattice_vectors`` are the host's; ``host`` is a copy of the
    host structure when the settings sum nuclear widths, and ``None``
    otherwise.
    """

    simulation_id: str
    title: str
    settings: PolarisationSettings
    sources: tuple[SimulationSource, ...]
    field_results: tuple[tuple[FieldResult, ...], ...]
    site_sources: tuple[str | None, ...]
    lattice_vectors: tuple[tuple[float, float, float], ...]
    host: Structure | None
    host_structure_id: UUID | None = None


def simulation_owner(simulation_id: str) -> str:
    """Return the ``data["owner"]`` of the simulation ``simulation_id``."""

    return f"{SIMULATION_OWNER_PREFIX}{simulation_id}"


def sources_applied_field_summary(
    sources: Sequence[FieldSource],
) -> StoredAppliedFieldSummary:
    """Summarize legacy stored applied-field magnitudes across ``sources`` using the science rule."""

    magnitudes: list[float] = []
    for source in sources:
        if source.applied_magnitudes_T:
            magnitudes.extend(source.applied_magnitudes_T)
        elif source.applied_T is not None:
            magnitudes.append(float(np.linalg.norm(np.asarray(source.applied_T, dtype=float))))
        else:
            return StoredAppliedFieldSummary("mixed", 0.0)
    return summarize_stored_applied_magnitudes_T(magnitudes)


def field_sources(document: ProjectDocument) -> list[FieldSource]:
    """Return the stored field results, the page first, then the workspaces in order."""

    sources = []
    for owner, title in _source_titles(document).items():
        source = _field_source(document, owner, title)
        if source is not None:
            sources.append(source)
    return sources


def field_results_for_source(document: ProjectDocument, owner: str) -> list[FieldResult]:
    """Return ``owner``'s stored field results as result objects."""

    record = magnetic_field_result(document, owner, MAGNETIC_FIELD_RESULT_TYPE)
    if record is None:
        raise PolarisationError(f"{owner!r} has no field results")
    return _field_results(record.data if isinstance(record.data, Mapping) else {})


def run_polarisation_simulation(
    document: ProjectDocument,
    *,
    title: str,
    settings: PolarisationSettings,
    sources: Sequence[SimulationSource],
    simulation_id: str | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> PolarisationSimulationRecord:
    """Simulate ``sources`` with ``settings`` and return the record, not yet stored.

    Each source's ``record_id`` is set to the field record it is simulated
    from. ``simulation_id`` recalculates an existing simulation in place.
    When ``should_stop`` returns ``True``, raises :class:`PolarisationCancelledError`.
    """

    return run_prepared_polarisation_simulation(
        prepare_polarisation_simulation(
            document,
            title=title,
            settings=settings,
            sources=sources,
            simulation_id=simulation_id,
        ),
        should_stop=should_stop,
    )


def prepare_polarisation_simulation(
    document: ProjectDocument,
    *,
    title: str,
    settings: PolarisationSettings,
    sources: Sequence[SimulationSource],
    simulation_id: str | None = None,
) -> PolarisationSimulationRequest:
    """Read what simulating ``sources`` with ``settings`` needs from ``document``.

    Refuses, with :class:`PolarisationError`, a selection without sources, a
    project without a host structure, a source selected twice or without
    field results, and a negative weight.
    """

    if not sources:
        raise PolarisationError("select at least one field result")
    host = active_host_structure(document)
    if host is None:
        raise PolarisationError("the project has no host structure")
    owners = [canonical_magnetic_field_owner(document, source.owner) for source in sources]
    if len(set(owners)) != len(owners):
        raise PolarisationError("a field result is selected more than once")
    titles = _source_titles(document)
    used: list[SimulationSource] = []
    field_results: list[tuple[FieldResult, ...]] = []
    site_sources: list[str | None] = []
    for source in sources:
        resolved_owner = canonical_magnetic_field_owner(document, source.owner)
        if resolved_owner.startswith(MAGNETIC_FIELD_ROW_OWNER_PREFIX):
            row_id = uuid_or_none(resolved_owner[len(MAGNETIC_FIELD_ROW_OWNER_PREFIX) :])
            row = None if row_id is None else document.magnetic_field_rows.get(row_id)
            if (
                row is not None
                and row.host_structure_id is not None
                and row.host_structure_id != host.id
            ):
                raise PolarisationError(
                    f"{row.label or source.title or source.owner} belongs to a different host structure"
                )
            if row is not None and resolved_owner not in titles:
                existing_record = magnetic_field_result(
                    document, resolved_owner, MAGNETIC_FIELD_RESULT_TYPE
                )
                if existing_record is not None:
                    raise PolarisationError(
                        f"{row.label or source.title or source.owner} is out of date; "
                        "recalculate it on Magnetic Fields first"
                    )
        record = (
            magnetic_field_result(document, resolved_owner, MAGNETIC_FIELD_RESULT_TYPE)
            if resolved_owner in titles
            else None
        )
        if record is None:
            raise PolarisationError(f"{source.title or source.owner} has no field results")
        if not source.weight >= 0.0:
            raise PolarisationError("source weights must be >= 0")
        data = record.data if isinstance(record.data, Mapping) else {}
        used.append(
            SimulationSource(
                owner=resolved_owner,
                record_id=str(record.id),
                title=titles[resolved_owner],
                weight=float(source.weight),
                calculation_version=data.get(CALCULATION_VERSION_KEY),
                plate_method_version=recorded_plate_method_version(
                    data, magnetic_field_owner_form(document, resolved_owner)
                ),
                translation_method_version=recorded_translation_method_version(
                    data, magnetic_field_owner_model(document, resolved_owner)
                ),
                host_moment_method_version=recorded_host_moment_method_version(
                    data, owner_host_moments_moved(document, resolved_owner)
                ),
                sphere_method_version=recorded_sphere_method_version(data),
            )
        )
        field_results.append(tuple(_field_results(data)))
        site_sources.append(field_result_site_source(data))
    return PolarisationSimulationRequest(
        simulation_id=simulation_id or uuid4().hex,
        title=title.strip() or "Simulation",
        settings=settings,
        sources=tuple(used),
        field_results=tuple(field_results),
        site_sources=tuple(site_sources),
        lattice_vectors=tuple((float(x), float(y), float(z)) for x, y, z in host.lattice_vectors),
        host=copy.deepcopy(host) if settings.include_nuclear_fields else None,
        host_structure_id=host.id,
    )


def _entry_multiplicity(entry: FieldResult) -> int:
    raw = getattr(entry, "multiplicity", 1)
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return 1
    return max(1, int(raw))


def flatten_weighted_field_results(
    weighted_entries: Sequence[tuple[float, Sequence[FieldResult]]],
) -> tuple[list[FieldResult], list[float]]:
    """Expand per-source ``(weight, field_results)`` pairs into flat results and entry weights.

    Each source's weight is split among its entries in proportion to their
    ``multiplicity``, matching :func:`run_prepared_polarisation_simulation`.
    Raises :class:`PolarisationError` if any weight is negative or non-finite,
    or if no positive weight remains.
    """

    raw_results: list[FieldResult] = []
    raw_weights: list[float] = []
    for source_weight, entries in weighted_entries:
        weight = float(source_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise PolarisationError("source weights must be >= 0")
        total_mult = sum(_entry_multiplicity(entry) for entry in entries)
        if total_mult <= 0:
            continue
        for entry in entries:
            mult = _entry_multiplicity(entry)
            raw_results.append(entry)
            raw_weights.append(weight * float(mult) / float(total_mult))
    if sum(raw_weights) <= 0.0:
        raise PolarisationError("at least one source needs a positive weight")
    return raw_results, raw_weights


def sources_grain_isotropy_warning(
    weighted_entries: Sequence[tuple[float, Sequence[FieldResult]]],
    *,
    include_nuclear_fields: bool = False,
    host: Structure | None = None,
) -> str | None:
    """Return the strong-collision grain-field isotropy warning for weighted sources, or ``None``.

    Expands grouped field results and (when ``include_nuclear_fields`` is true
    and ``host`` is supplied) includes cached nuclear dipolar covariance tensors
    using the same weighting and expansion path as
    :func:`run_prepared_polarisation_simulation`.
    """

    raw_results, raw_weights = flatten_weighted_field_results(weighted_entries)
    internal_results = [strip_applied_field(entry) for entry in raw_results]
    expanded, weights, _ = expand_grouped_field_results(
        internal_results,
        site_weights=raw_weights,
        polycrystalline=False,
        expand_for_nuclear_widths=bool(include_nuclear_fields),
    )
    tensors = None
    if include_nuclear_fields and host is not None and host.species and host.lattice_vectors:
        tensors = cached_nuclear_width_tensors(
            host,
            [result.muon_position for result in expanded],
            site_labels=[result.site_label for result in expanded],
        )
    return grain_field_isotropy_warning(
        expanded,
        site_weights=weights,
        nuclear_width_tensors=tensors,
    )


def run_prepared_polarisation_simulation(
    request: PolarisationSimulationRequest,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> PolarisationSimulationRecord:
    """Simulate ``request`` and return the record, not yet stored; reads no project."""

    _check_stop(should_stop)
    settings = request.settings
    host = request.host
    site_sources = request.site_sources
    raw_results, raw_weights = flatten_weighted_field_results(
        [
            (float(source.weight), entries)
            for source, entries in zip(request.sources, request.field_results, strict=True)
        ]
    )
    resolved_applied_T = resolve_applied_field_T(settings, raw_results)
    internal_results = [strip_applied_field(entry) for entry in raw_results]
    applied_vector = (0.0, 0.0, resolved_applied_T) if resolved_applied_T > 0.0 else None
    results, weights, _tensors = expand_grouped_field_results(
        internal_results,
        site_weights=raw_weights,
        applied_field=applied_vector,
        polycrystalline=bool(settings.polycrystalline),
        expand_for_nuclear_widths=bool(settings.include_nuclear_fields),
    )
    tensors = None
    if settings.include_nuclear_fields and host is not None:
        _check_stop(should_stop)
        # Use symmetry-orbit reduction and the bounded LRU cache across sites and runs.
        tensors = cached_nuclear_width_tensors(
            host,
            [result.muon_position for result in results],
            site_labels=[result.site_label for result in results],
        )
        _check_stop(should_stop)
    effective_settings = (
        settings
        if settings.applied_field_mT > 0.0 or resolved_applied_T == 0.0
        else replace(settings, applied_field_mT=resolved_applied_T * 1e3)
    )
    simulation = simulate_polarisation(
        effective_settings,
        results,
        lattice_vectors=request.lattice_vectors,
        site_weights=weights,
        nuclear_width_tensors=tensors,
        should_stop=should_stop,
    )
    return PolarisationSimulationRecord(
        simulation_id=request.simulation_id,
        title=request.title,
        settings=effective_settings,
        sources=request.sources,
        simulation=simulation,
        site_source=UEP_SITE_SOURCE
        if any(is_unrelaxed_site_source(item) for item in site_sources)
        else next((item for item in site_sources if item), None),
        host_structure_id=request.host_structure_id,
    )


def store_polarisation_simulation(
    document: ProjectDocument, record: PolarisationSimulationRecord
) -> Result:
    """Store ``record``, replacing the simulation of the same id, and return the record.

    Records optional ``host_structure_id`` on ``Result.data`` so simulations
    scope cleanly to their host structure without advancing the project schema
    version. A simulation that gives different data is also recorded as a
    finding.
    """

    existing = _simulation_result(document, record.simulation_id)
    # The static trace is "result", where polarisation_result reads it.
    traces = record.simulation.to_json()
    data: dict[str, Any] = {
        "owner": record.owner,
        "simulation_id": record.simulation_id,
        "title": record.title,
        "settings": record.settings.to_json(),
        "sources": [source.to_json() for source in record.sources],
        "result": traces.pop("static"),
        **traces,
    }
    host_id = (
        record.host_structure_id
        if record.host_structure_id is not None
        else _inferred_host_structure_id_from_sources(document, record.sources)
    )
    if host_id is not None:
        data["host_structure_id"] = str(host_id)
    if record.site_source:
        data["site_source"] = record.site_source
    if existing is not None:
        if existing.data == data:
            return existing
        del document.results[existing.id]
    result = Result(result_type=MUON_POLARISATION_RESULT_TYPE, data=data)
    if existing is not None:
        result.created_at = existing.created_at
    document.results[result.id] = result
    record_finding(document, _polarisation_simulated_record(record))
    return result


def _polarisation_simulated_record(record: PolarisationSimulationRecord) -> ProvenanceRecord:
    """Return the finding of a stored simulation: what was asked for, and from what."""

    settings = record.settings.to_json()
    sources = [source.to_json() for source in record.sources]
    return ProvenanceRecord(
        action="polarisation_simulated",
        workflow_stage=WorkflowStage.MAGNETIC_FIELD,
        actor="user",
        description=f"Simulated the muon polarisation '{record.title}'",
        parameters={
            "simulation_id": record.simulation_id,
            "title": record.title,
            "settings": settings,
            "sources": sources,
            "site_count": len(record.simulation.static.site_labels),
            "estimate": record.estimate,
            "warnings": list(record.simulation.warnings),
            SUBJECT_KEY: record.simulation_id,
            FINGERPRINT_KEY: input_fingerprint(
                settings,
                [(source["record_id"], source["weight"]) for source in sources],
            ),
        },
    )


def source_host_lattice_vectors(
    document: ProjectDocument,
    sources: Sequence[SimulationSource],
) -> list[list[float]] | None:
    """Return the lattice vectors of the single host structure ``sources`` belong to, or ``None``.

    Resolves each source through its canonical magnetic-field row owner to the
    row's ``host_structure_id``. When every source identifies the same host in
    ``document.structures``, returns that host's lattice vectors. When any
    source's host is unknown (for example an unmigrated legacy page/workspace
    owner or a removed row), returns the sole host's lattice vectors only if
    ``document`` has a single host structure; otherwise returns ``None`` so
    legacy settings migration warns rather than assuming the active host's cell.
    """

    row_host_ids: set[UUID] = set()
    has_unknown = False
    for source in sources:
        resolved_owner = canonical_magnetic_field_owner(document, source.owner)
        if resolved_owner.startswith(MAGNETIC_FIELD_ROW_OWNER_PREFIX):
            row_id = uuid_or_none(resolved_owner[len(MAGNETIC_FIELD_ROW_OWNER_PREFIX) :])
            row = None if row_id is None else document.magnetic_field_rows.get(row_id)
            if row is not None and row.host_structure_id is not None:
                row_host_ids.add(row.host_structure_id)
                continue
        has_unknown = True

    if len(row_host_ids) > 1:
        return None
    if sources and not has_unknown and len(row_host_ids) == 1:
        host = document.structures.get(next(iter(row_host_ids)))
        return host.lattice_vectors if host is not None and host.lattice_vectors else None

    from mufinder.services import supercell_assets

    candidate_host_ids: set[UUID] = set()
    if (
        document.project.host_structure_id is not None
        and document.project.host_structure_id in document.structures
    ):
        candidate_host_ids.add(document.project.host_structure_id)
    for row in document.magnetic_field_rows.values():
        if row.host_structure_id is not None and row.host_structure_id in document.structures:
            candidate_host_ids.add(row.host_structure_id)
    for structure in document.structures.values():
        if (
            structure.origin in ("imported", "pristine_relaxation")
            and supercell_assets.supercell_asset(structure) is None
        ):
            candidate_host_ids.add(structure.id)
    if len(candidate_host_ids) == 1:
        sole_id = next(iter(candidate_host_ids))
        if not row_host_ids or row_host_ids == {sole_id}:
            host = document.structures[sole_id]
            return host.lattice_vectors if host.lattice_vectors else None
    return None


def polarisation_simulations(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None = None,
    all_hosts: bool = False,
) -> list[PolarisationSimulationRecord]:
    """Return the stored simulations for the active host (or all hosts), oldest first.

    Checks ``data["host_structure_id"]`` first, falls back to the host of
    referenced ``MagneticFieldRow`` records, and keeps unscoped legacy records
    visible when no host can be inferred. Malformed records are skipped.
    """

    target_host = (
        None
        if all_hosts
        else (
            host_structure_id
            if host_structure_id is not None
            else document.project.host_structure_id
        )
    )
    records = []
    for result in sorted(document.results.values(), key=lambda item: item.created_at):
        decoded = _simulation_header(document, result)
        if decoded is None:
            continue
        summary, data, load_warnings = decoded
        if (
            target_host is not None
            and summary.host_structure_id is not None
            and summary.host_structure_id != target_host
        ):
            continue
        record = _simulation_from_decoded(
            summary, data, load_warnings, created_at=result.created_at
        )
        if record is not None:
            records.append(record)
    return records


def polarisation_simulation(
    document: ProjectDocument, simulation_id: str
) -> PolarisationSimulationRecord | None:
    """Return the stored simulation ``simulation_id``, or ``None``."""

    result = _simulation_result(document, simulation_id)
    return None if result is None else _simulation_from_result(document, result)


def remove_polarisation_simulation(document: ProjectDocument, simulation_id: str) -> None:
    """Delete the stored simulation ``simulation_id``, if there is one."""

    result = _simulation_result(document, simulation_id)
    if result is not None:
        del document.results[result.id]


def rename_polarisation_simulation(
    document: ProjectDocument,
    simulation_id: str,
    title: str,
) -> Result:
    """Rename the stored simulation ``simulation_id`` without altering its traces or settings."""

    existing = _simulation_result(document, simulation_id)
    if existing is None or not isinstance(existing.data, Mapping):
        raise PolarisationError(f"simulation {simulation_id!r} does not exist")
    cleaned = str(title).strip()
    if not cleaned:
        raise PolarisationError("simulation title must not be empty")
    if existing.data.get("title") == cleaned:
        return existing
    updated_data = {**existing.data, "title": cleaned}
    del document.results[existing.id]
    replacement = Result(result_type=MUON_POLARISATION_RESULT_TYPE, data=updated_data)
    replacement.created_at = existing.created_at
    document.results[replacement.id] = replacement
    return replacement


def polarisation_simulation_summaries(
    document: ProjectDocument,
    *,
    host_structure_id: UUID | None = None,
    all_hosts: bool = False,
) -> list[SimulationSummary]:
    """Return the stored simulations for the active host without decoding traces, oldest first.

    Malformed records are skipped, as by :func:`polarisation_simulations`.
    """

    target_host = (
        None
        if all_hosts
        else (
            host_structure_id
            if host_structure_id is not None
            else document.project.host_structure_id
        )
    )
    summaries = []
    for result in sorted(document.results.values(), key=lambda item: item.created_at):
        decoded = _simulation_header(document, result)
        if decoded is None:
            continue
        summary = decoded[0]
        if (
            target_host is not None
            and summary.host_structure_id is not None
            and summary.host_structure_id != target_host
        ):
            continue
        summaries.append(summary)
    return summaries


def duplicate_simulation_title(existing_titles: Iterable[str], base_title: str) -> str:
    """Return a unique ``'<stem> copy'`` / ``'<stem> copy N'`` title avoiding ``existing_titles``."""

    cleaned = str(base_title).strip() or "Simulation"
    stem = _COPY_SUFFIX_RE.sub("", cleaned).strip() or "Simulation"
    taken = {str(item).strip().casefold() for item in existing_titles if str(item).strip()}
    candidate = f"{stem} copy"
    number = 2
    while candidate.casefold() in taken:
        candidate = f"{stem} copy {number}"
        number += 1
    return candidate


def default_simulation_title(
    sources: Sequence[FieldSource | SimulationSource],
    settings: PolarisationSettings,
) -> str:
    """Build a concise default simulation title from ``sources`` and ``settings``."""

    geom_part = _geometry_field_label(settings)
    sample_part = "powder" if settings.polycrystalline else "single crystal"
    body = f"{geom_part} {sample_part}"
    if settings.dynamics_model == "strong_collision" and settings.collision_rate_per_us > 0.0:
        body = f"{body}, ν = {settings.collision_rate_per_us:g} μs⁻¹"
    if len(sources) == 1:
        source_title = str(sources[0].title).strip()
        if source_title:
            return f"{source_title} · {body}"
    elif len(sources) > 1:
        return f"{plural(len(sources), 'source')} · {body}"
    return body


def format_experiment_summary(settings: PolarisationSettings) -> str:
    """Format a concise UI-free summary of geometry, applied field, sample and orientation."""

    geom_part = _geometry_field_label(settings)
    if settings.polycrystalline:
        return f"{geom_part} · polycrystal"
    beam = _format_uvw(settings.crystal_along_beam_uvw)
    if settings.geometry == "transverse":
        spin = _format_uvw(settings.crystal_along_spin_uvw)
        return f"{geom_part} · single crystal ({beam} ∥ beam, {spin} → spin)"
    return f"{geom_part} · single crystal ({beam} ∥ beam)"


def format_relaxation_summary(settings: PolarisationSettings) -> str:
    """Format a concise UI-free summary of nuclear fields and relaxation/dynamics settings."""

    dynamics_text = "Static"
    if settings.dynamics_model == "phenomenological":
        rates: list[str] = []
        if settings.lambda_z_per_us > 0.0:
            rates.append(f"λz = {settings.lambda_z_per_us:g} μs⁻¹")
        if settings.sigma_per_us > 0.0:
            rates.append(f"σ = {settings.sigma_per_us:g} μs⁻¹")
        if rates:
            dynamics_text = ", ".join(rates)
    elif settings.dynamics_model == "strong_collision" and settings.collision_rate_per_us > 0.0:
        dynamics_text = f"Strong collision (ν = {settings.collision_rate_per_us:g} μs⁻¹)"
    if settings.include_nuclear_fields:
        return f"{dynamics_text} · nuclear fields"
    return dynamics_text


def recommended_initial_time_limit_us(
    simulation: PolarisationSimulation | PolarisationSimulationRecord,
) -> float | None:
    """Return ~20 periods of the dominant non-DC oscillation peak, or ``None`` if non-oscillatory.

    Inspects the baseline-subtracted Fourier spectrum of the displayed trace
    for a sharp, prominent non-DC oscillation peak (quality factor
    ``f_dom / FWHM >= 1.5``, peak height at least 10 % of the spectrum maximum,
    and separated from the DC lobe by a valley below half its height). Returns
    ``20 / f_dom`` when clear oscillations exist and ``20 / f_dom < 0.8 * end_time_us``;
    returns ``None`` for non-oscillatory traces (such as static Kubo–Toyabe or
    pure exponential relaxation) and for slow oscillations already well resolved
    across the full time window.
    """

    sim = (
        simulation.simulation
        if isinstance(simulation, PolarisationSimulationRecord)
        else simulation
    )
    times = np.asarray(sim.static.times_us, dtype=float)
    shown = np.asarray(sim.shown_polarisation, dtype=float)
    if times.size < 2 or shown.size != times.size:
        return None
    end_time_us = float(times[-1] - times[0])
    if not math.isfinite(end_time_us) or end_time_us <= 0.0:
        return None
    if float(np.max(shown) - np.min(shown)) < _INITIAL_ZOOM_MIN_SPAN:
        return None

    if (
        sim.subtract_baseline
        and sim.padding_factor >= 2
        and sim.apodisation_sigma_us is None
        and sim.apodisation_lambda_us is None
    ):
        spectrum = sim.spectrum
    else:
        spectrum = calculate_spectrum(
            times,
            shown,
            subtract_baseline=True,
            padding_factor=DEFAULT_PADDING_FACTOR,
        )
    frequencies = np.asarray(spectrum.frequencies_MHz, dtype=float)
    amplitudes = np.asarray(spectrum.amplitudes, dtype=float)
    if amplitudes.size < 3:
        return None
    a_max = float(np.max(amplitudes))
    if not math.isfinite(a_max) or a_max <= 0.0:
        return None

    # Walk past the monotone DC lobe starting at f = 0.
    dc_end = 0
    while dc_end + 1 < amplitudes.size and amplitudes[dc_end + 1] <= amplitudes[dc_end]:
        dc_end += 1

    peaks = [
        index
        for index in range(max(1, dc_end), amplitudes.size - 1)
        if amplitudes[index] >= amplitudes[index - 1]
        and amplitudes[index] >= amplitudes[index + 1]
        and (amplitudes[index] > amplitudes[index - 1] or amplitudes[index] > amplitudes[index + 1])
    ]
    if not peaks:
        return None

    dom = max(peaks, key=lambda idx: float(amplitudes[idx]))
    f_dom = float(frequencies[dom])
    a_dom = float(amplitudes[dom])
    if f_dom <= 0.0 or a_dom < _INITIAL_ZOOM_MIN_PEAK_RATIO * a_max:
        return None

    left_valley = float(np.min(amplitudes[dc_end : dom + 1])) if dom > dc_end else a_dom
    if left_valley > _INITIAL_ZOOM_MAX_VALLEY_RATIO * a_dom:
        return None

    half = 0.5 * a_dom
    lo = dom
    while lo > 0 and amplitudes[lo] >= half:
        lo -= 1
    hi = dom
    while hi < amplitudes.size - 1 and amplitudes[hi] >= half:
        hi += 1
    fwhm = float(frequencies[hi] - frequencies[lo])
    if fwhm <= 0.0 or (f_dom / fwhm) < _INITIAL_ZOOM_MIN_Q:
        return None

    limit_us = _INITIAL_ZOOM_PERIODS / f_dom
    if not (0.0 < limit_us < _INITIAL_ZOOM_MAX_FRACTION * end_time_us):
        return None
    return limit_us


def older_fields_note(
    older: Sequence[SimulationSource],
    stale: Sequence[SimulationSource],
    removed: Sequence[SimulationSource],
) -> str:
    """The note for a simulation that ran from the ``older`` sources' fields.

    A source also in ``stale`` has had its fields replaced or removed, so only the
    simulation is left to run again, once every source in ``removed`` has fields.
    """

    names = ", ".join(source.title for source in older)
    if removed:
        update = _UNTIL_FIELDS_EXIST
    elif all(source in stale for source in older):
        update = "Recalculate it to update."
    else:
        update = "Calculate them to update, then recalculate this simulation."
    return f"This simulation used fields of {names} calculated with an older method. {update}"


def stale_fields_note(
    stale: Sequence[SimulationSource],
    removed: Sequence[SimulationSource],
    *,
    out_of_date: Sequence[SimulationSource] = (),
) -> str:
    """The note for a simulation whose sources' fields were replaced, edited, or removed."""

    removed_set = set(removed)
    out_of_date_set = set(out_of_date) - removed_set
    replaced = [
        source for source in stale if source not in removed_set and source not in out_of_date_set
    ]
    edited = [source for source in out_of_date if source not in removed_set]
    changes: list[str] = []
    if replaced:
        changes.append(
            f"the fields of {', '.join(source.title or source.owner for source in replaced)} were recalculated"
        )
    if edited:
        changes.append(
            f"the local-field inputs of {', '.join(source.title or source.owner for source in edited)} were edited"
        )
    if removed:
        changes.append(
            f"the fields of {', '.join(source.title or source.owner for source in removed)} were removed"
        )
    if removed:
        update = _UNTIL_FIELDS_EXIST
    elif edited:
        update = "Recalculate those local-field rows on Local fields before recalculating this simulation."
    else:
        update = "Recalculate it to use the current fields."
    return f"Stale: {' and '.join(changes)} since this simulation ran. {update}"


def polarisation_export_table(
    record: PolarisationSimulationRecord,
    *,
    provenance: ExportProvenance = ExportProvenance(),
    stale: Sequence[SimulationSource] = (),
    removed: Sequence[SimulationSource] = (),
    older: Sequence[SimulationSource] = (),
) -> TableExport:
    """Build the simulation table export: settings, resolved numerical notes, traces, and spectrum.

    ``stale`` are the sources whose fields were replaced or removed since the
    simulation ran, and ``removed`` those of them with no fields now.
    """

    static = record.simulation.static
    notes = [
        f"Simulation: {record.title}",
        f"Sources: {', '.join(f'{s.title} (weight {s.weight:g})' for s in record.sources)}",
    ]
    if record.estimate:
        notes.append(f"Estimate: {UNRELAXED_RESULTS_NOTE}")
    if older:
        notes.append(f"Older method: {older_fields_note(older, stale, removed)}")
    for key, value in record.settings.to_json().items():
        notes.append(f"{key}: {value}")
    resolved = record.simulation.numerical_parameters
    notes.append(f"time_points: {resolved['time_points']}")
    sphere_value = resolved["sphere_points"]
    notes.append(f"sphere_points: {'not used' if sphere_value is None else sphere_value}")
    notes.append(f"dynamics_method: {resolved['dynamics_method']}")
    notes.append(f"subtract_baseline: {resolved['subtract_baseline']}")
    notes.append(f"padding_factor: {resolved['padding_factor']}")
    if resolved["apodisation_sigma_us"] is not None:
        notes.append(f"apodisation_sigma_us: {resolved['apodisation_sigma_us']}")
    if resolved["apodisation_lambda_us"] is not None:
        notes.append(f"apodisation_lambda_us: {resolved['apodisation_lambda_us']}")
    for warning in record.simulation.warnings:
        notes.append(f"Warning: {warning}")
    labels = _unique_column_labels(static.site_labels)
    time_columns = [
        TableColumn("t_us", static.times_us, unit="μs"),
        *(
            TableColumn(f"P_{label}", values)
            for label, values in zip(labels, np.atleast_2d(static.site_polarisations), strict=True)
        ),
        TableColumn("P_average", static.polarisation),
    ]
    if record.simulation.dynamic is not None:
        time_columns.append(TableColumn("P_dynamic", record.simulation.dynamic.polarisation))
    spectrum = record.simulation.spectrum
    spectrum_columns = (
        TableColumn("f_MHz", spectrum.frequencies_MHz, unit="MHz"),
        TableColumn("B_T", spectrum.fields_T, unit="T"),
        TableColumn("amplitude_per_MHz", spectrum.amplitudes, unit="MHz⁻¹"),
    )
    return TableExport(
        title="MuFinder polarisation export",
        sections=(
            TableSection(time_columns, title="Time domain"),
            TableSection(spectrum_columns, title="Spectrum"),
        ),
        provenance=provenance,
        notes=notes,
    )


def stale_sources(
    document: ProjectDocument, record: PolarisationSimulationRecord | SimulationSummary
) -> list[SimulationSource]:
    """Return the sources whose fields were recalculated or removed since ``record`` ran."""

    stale = []
    for source in record.sources:
        current = magnetic_field_result(document, source.owner, MAGNETIC_FIELD_RESULT_TYPE)
        if current is None or str(current.id) != source.record_id:
            stale.append(source)
    return stale


def removed_sources(
    document: ProjectDocument, record: PolarisationSimulationRecord | SimulationSummary
) -> list[SimulationSource]:
    """Return the sources with no fields now, so ``record`` cannot be recalculated yet."""

    return [
        source
        for source in record.sources
        if magnetic_field_result(document, source.owner, MAGNETIC_FIELD_RESULT_TYPE) is None
    ]


def out_of_date_sources(
    document: ProjectDocument,
    record: PolarisationSimulationRecord | SimulationSummary,
    *,
    ready_owners: Collection[str] | None = None,
) -> list[SimulationSource]:
    """Return sources that still hold an older field record but whose local-field row is not ready.

    A durable ``MagneticFieldRow`` whose inputs were edited (or whose
    recalculation failed or needs configuration) retains its older stored field
    record until recalculated, yet :func:`prepare_polarisation_simulation`
    refuses it until its local fields are recalculated.
    """

    available = (
        {canonical_magnetic_field_owner(document, src.owner) for src in field_sources(document)}
        if ready_owners is None
        else set(ready_owners)
    )
    out_of_date: list[SimulationSource] = []
    for source in record.sources:
        if magnetic_field_result(document, source.owner, MAGNETIC_FIELD_RESULT_TYPE) is None:
            continue
        resolved_owner = canonical_magnetic_field_owner(document, source.owner)
        if resolved_owner not in available:
            out_of_date.append(source)
    return out_of_date


def simulation_source_job_ids(
    document: ProjectDocument, record: PolarisationSimulationRecord | SimulationSummary
) -> list[UUID]:
    """Return the jobs the muon sites of ``record``'s field sources come from, each once.

    A source's site is the one its page or workspace saved with the fields
    (:func:`~mufinder.services.magnetic_field_sites.site_source_job_ids`). A
    source whose fields were recalculated or removed since ``record`` ran
    (:func:`stale_sources`) names none, since its saved site may no longer be
    the one the simulation used.
    """

    stale = stale_sources(document, record)
    ids: list[UUID] = []
    for source in record.sources:
        if source in stale:
            continue
        resolved_owner = canonical_magnetic_field_owner(document, source.owner)
        if resolved_owner.startswith(MAGNETIC_FIELD_ROW_OWNER_PREFIX):
            field_record = magnetic_field_result(
                document, resolved_owner, MAGNETIC_FIELD_RESULT_TYPE
            )
            recorded_job_id = (
                uuid_or_none(field_record.data.get("source_job_id"))
                if field_record is not None and isinstance(field_record.data, Mapping)
                else None
            )
            if recorded_job_id is not None:
                if recorded_job_id not in ids:
                    ids.append(recorded_job_id)
                continue
            row_id = uuid_or_none(resolved_owner[len(MAGNETIC_FIELD_ROW_OWNER_PREFIX) :])
            row = None if row_id is None else document.magnetic_field_rows.get(row_id)
            if row is not None:
                from mufinder.services.magnetic_field_rows import magnetic_field_row_fingerprint

                if (
                    row.stopping_site_id is not None
                    and row.calculated_fingerprint is not None
                    and row.calculated_fingerprint == magnetic_field_row_fingerprint(document, row)
                ):
                    stopping_site = document.stopping_sites.get(row.stopping_site_id)
                    if (
                        stopping_site is not None
                        and stopping_site.representative_job_id is not None
                        and stopping_site.representative_job_id not in ids
                    ):
                        ids.append(stopping_site.representative_job_id)
                continue
        form = magnetic_field_owner_form(document, source.owner)
        site = form.get("selected_muon_site") if form is not None else None
        properties = site.get("properties") if isinstance(site, Mapping) else None
        for job_id in site_source_job_ids(properties if isinstance(properties, Mapping) else None):
            if job_id not in ids:
                ids.append(job_id)
    return ids


def older_method_sources(
    record: PolarisationSimulationRecord | SimulationSummary,
    document: ProjectDocument | None,
) -> list[SimulationSource]:
    """Return the sources whose fields, when ``record`` ran, came from an older method.

    ``document`` holds the saved forms that decide for a source with no plate method version,
    and the spin records that decide for one with no host moment method version.
    """

    return [
        source
        for source in record.sources
        if field_result_uses_older_method(
            {
                CALCULATION_VERSION_KEY: source.calculation_version,
                PLATE_METHOD_VERSION_KEY: source.plate_method_version,
                TRANSLATION_METHOD_VERSION_KEY: _source_translation_method_version(
                    source, document
                ),
                HOST_MOMENT_METHOD_VERSION_KEY: _source_host_moment_method_version(
                    source, document
                ),
                SPHERE_METHOD_VERSION_KEY: source.sphere_method_version,
            },
            None if document is None else magnetic_field_owner_form(document, source.owner),
        )
    ]


def _source_host_moment_method_version(
    source: SimulationSource, document: ProjectDocument | None
) -> object:
    """Return a source's host moment method version, reading its field record if it has none.

    A source saved before the version was recorded takes it from the field record it ran
    from, while that record is still there, and otherwise from its owner's spin record.
    """

    if source.host_moment_method_version is not None or document is None:
        return source.host_moment_method_version
    record = magnetic_field_result(document, source.owner, MAGNETIC_FIELD_RESULT_TYPE)
    data = (
        record.data
        if record is not None
        and str(record.id) == str(source.record_id)
        and isinstance(record.data, Mapping)
        else {}
    )
    return recorded_host_moment_method_version(
        data, owner_host_moments_moved(document, source.owner)
    )


def _source_translation_method_version(
    source: SimulationSource, document: ProjectDocument | None
) -> object:
    """Return a source's translation method version, reading its field record if it has none."""

    contextual_version = type(
        source.translation_method_version
    ) is int and source.translation_method_version in (TRANSLATION_METHOD_NOT_USED, 2)
    if source.translation_method_version is not None and not contextual_version:
        return source.translation_method_version
    record = (
        None
        if document is None
        else magnetic_field_result(document, source.owner, MAGNETIC_FIELD_RESULT_TYPE)
    )
    if record is not None and str(record.id) != str(source.record_id):
        record = None
    if contextual_version and (record is None or not isinstance(record.data, Mapping)):
        # Without the original record, keep the recorded method's conservative status.
        return source.translation_method_version
    if record is None or not isinstance(record.data, Mapping):
        return TRANSLATION_METHOD_NOT_USED
    return recorded_translation_method_version(
        record.data, magnetic_field_owner_model(document, source.owner)
    )


def _has_samples(payload: Mapping[str, object]) -> bool:
    """Return whether a saved distribution entry holds samples, compact or raw."""

    return distribution_has_samples(payload)


def _field_source(document: ProjectDocument, owner: str, title: str) -> FieldSource | None:
    """Describe ``owner``'s field record from its payload, without decoding the samples."""

    record = magnetic_field_result(document, owner, MAGNETIC_FIELD_RESULT_TYPE)
    if record is None:
        return None
    data = record.data if isinstance(record.data, Mapping) else {}
    kind = str(data.get("kind", ""))
    payloads = data.get("results")
    if (
        kind not in _FIELD_KINDS
        or not isinstance(payloads, list)
        or not payloads
        or not all(
            isinstance(payload, Mapping) and _FIELD_KEYS[kind] <= payload.keys()
            for payload in payloads
        )
    ):
        return None
    if kind == "distribution" and not all(_has_samples(payload) for payload in payloads):
        return None
    try:
        applied = {stored_applied_field_T(payload) for payload in payloads}
        magnitudes = tuple(
            mag for payload in payloads for mag in stored_applied_magnitudes_T(payload)
        )
    except (TypeError, ValueError, PolarisationError):
        return None

    from mufinder.services.magnetic_field_rows import (
        row_fractional_position,
        row_id_from_owner,
        row_site_text,
        summarize_field_result_data,
    )

    site_labels = tuple(str(payload.get("site_label", "")) for payload in payloads)
    row_id = row_id_from_owner(owner)
    row = None if row_id is None else document.magnetic_field_rows.get(row_id)
    if row is not None:
        site_text = row_site_text(document, row)
        saved_struct = (
            document.magnetic_structures.get(row.magnetic_structure_id)
            if row.magnetic_structure_id is not None
            else None
        )
        magnetic_structure_name = saved_struct.name.strip() if saved_struct is not None else ""
        saved_sample = (
            document.magnetic_samples.get(row.sample_id) if row.sample_id is not None else None
        )
        sample_name = saved_sample.name.strip() if saved_sample is not None else ""
    else:
        form = magnetic_field_owner_form(document, owner)
        raw_site = form.get("selected_muon_site") if isinstance(form, Mapping) else None
        form_label = str(raw_site.get("label", "")).strip() if isinstance(raw_site, Mapping) else ""
        if form_label:
            site_text = form_label
        elif len(site_labels) == 1:
            site_text = site_labels[0]
        elif site_labels:
            site_text = f"{site_labels[0]} (+{len(site_labels) - 1})"
        else:
            site_text = ""
        magnetic_structure_name = ""
        sample_name = ""

    summary = summarize_field_result_data(document, owner, data)
    positions = _extract_muon_positions(payloads)
    if not positions and row is not None:
        row_pos = row_fractional_position(document, row)
        if row_pos is not None:
            positions = (row_pos,)

    return FieldSource(
        owner=owner,
        record_id=str(record.id),
        title=title,
        kind=kind,
        site_labels=site_labels,
        site_source=field_result_site_source(data),
        applied_T=applied.pop() if len(applied) == 1 else None,
        applied_magnitudes_T=magnitudes,
        row_id=row_id if row is not None else None,
        site_text=site_text,
        magnetic_structure_name=magnetic_structure_name,
        sample_name=sample_name,
        field_summary=summary.text,
        has_warning=bool(summary.warnings),
        muon_positions=positions,
    )


def _source_titles(document: ProjectDocument) -> dict[str, str]:
    """The active host's owners that can hold field results: durable rows, plus uncovered legacy page results."""

    titles: dict[str, str] = {}
    # Cover legacy aliases across ALL hosts so an inactive host's migrated page/workspace
    # is never re-added as an uncovered legacy source on the active host.
    covered_legacy = {
        row.legacy_owner for row in document.magnetic_field_rows.values() if row.legacy_owner
    }
    active_host_id = document.project.host_structure_id
    rows = sorted(
        (
            row
            for row in document.magnetic_field_rows.values()
            if active_host_id is None
            or row.host_structure_id is None
            or row.host_structure_id == active_host_id
        ),
        key=lambda row: (row.position, row.created_at, str(row.id)),
    )
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowStatus,
        magnetic_field_row_status_detail,
    )

    for row in rows:
        if (
            magnetic_field_row_status_detail(document, row).status
            is not MagneticFieldRowStatus.COMPLETED
        ):
            continue
        owner = magnetic_field_row_owner(row.id)
        titles[owner] = row.label.strip() or MAGNETIC_FIELD_PAGE_TITLE
    if MAGNETIC_FIELD_PAGE_OWNER not in covered_legacy:
        titles[MAGNETIC_FIELD_PAGE_OWNER] = MAGNETIC_FIELD_PAGE_TITLE
    raw_workspaces = document.ui_state.get("magnetic_field_workspaces")
    if isinstance(raw_workspaces, list):
        for entry in raw_workspaces:
            if not isinstance(entry, Mapping):
                continue
            owner = str(entry.get("id", "")).strip()
            if owner and owner not in covered_legacy and owner not in titles:
                titles[owner] = str(entry.get("title", "")).strip() or MAGNETIC_FIELD_PAGE_TITLE
    return titles


def _field_results(data: Mapping[str, Any]) -> list[FieldResult]:
    kind = data.get("kind")
    payloads = data.get("results")
    if not isinstance(payloads, list) or not payloads:
        raise PolarisationError("the field record holds no results")
    decode = _FIELD_KINDS.get(str(kind))
    if decode is None:
        raise PolarisationError(f"unknown field result kind {kind!r}")
    try:
        results = [decode(payload) for payload in payloads]
    except (KeyError, TypeError, ValueError) as exc:
        raise PolarisationError(f"malformed field results: {exc}") from exc
    if any(
        isinstance(result, MagneticFieldDistributionResult) and result.fields_T.shape[0] == 0
        for result in results
    ):
        raise PolarisationError("a field distribution holds no samples")
    return results


def _simulation_result(document: ProjectDocument, simulation_id: str) -> Result | None:
    owner = simulation_owner(simulation_id)
    return next(
        (
            result
            for result in document.results.values()
            if result.result_type == MUON_POLARISATION_RESULT_TYPE
            and isinstance(result.data, Mapping)
            and result.data.get("owner") == owner
        ),
        None,
    )


def _simulation_header(
    document: ProjectDocument,
    result: Result,
) -> tuple[SimulationSummary, Mapping[str, Any], tuple[str, ...]] | None:
    """The summary of a simulation record, its data and any legacy load warnings."""

    data = result.data
    if result.result_type != MUON_POLARISATION_RESULT_TYPE or not isinstance(data, Mapping):
        return None
    owner = str(data.get("owner", ""))
    if not owner.startswith(SIMULATION_OWNER_PREFIX):
        return None
    try:
        raw_result = data["result"]
        # A record whose traces are missing is malformed for both readers.
        if not isinstance(raw_result, Mapping):
            return None
        sources = tuple(SimulationSource.from_json(item) for item in data["sources"])
        host_id = _simulation_host_structure_id(document, data, sources)
        host_struct = document.structures.get(host_id) if host_id is not None else None
        lattice_vectors = (
            host_struct.lattice_vectors
            if host_struct is not None and host_struct.lattice_vectors
            else source_host_lattice_vectors(document, sources)
        )
        settings, load_warnings = PolarisationSettings.from_json_with_warnings(
            data["settings"],
            lattice_vectors=lattice_vectors,
            fallback_applied_field_T=raw_result.get("applied_field_T"),
        )
    except (KeyError, TypeError, ValueError, PolarisationError):
        return None
    summary = SimulationSummary(
        simulation_id=owner.removeprefix(SIMULATION_OWNER_PREFIX),
        title=str(data.get("title", "Simulation")),
        settings=settings,
        sources=sources,
        site_source=str(data["site_source"]) if data.get("site_source") else None,
        result_id=str(result.id),
        host_structure_id=host_id,
    )
    return summary, data, load_warnings


def _simulation_from_decoded(
    summary: SimulationSummary,
    data: Mapping[str, Any],
    load_warnings: tuple[str, ...],
    *,
    created_at: datetime | None,
) -> PolarisationSimulationRecord | None:
    try:
        simulation = PolarisationSimulation.from_json(
            {**data, "static": data["result"]}, summary.settings
        )
    except (KeyError, TypeError, ValueError, PolarisationError):
        return None
    extra_warnings = tuple(
        warning for warning in load_warnings if warning not in simulation.warnings
    )
    if extra_warnings:
        simulation = replace(simulation, warnings=simulation.warnings + extra_warnings)
    return PolarisationSimulationRecord(
        simulation_id=summary.simulation_id,
        title=summary.title,
        settings=summary.settings,
        sources=summary.sources,
        simulation=simulation,
        site_source=summary.site_source,
        created_at=created_at,
        host_structure_id=summary.host_structure_id,
    )


def _simulation_from_result(
    document: ProjectDocument,
    result: Result,
) -> PolarisationSimulationRecord | None:
    decoded = _simulation_header(document, result)
    if decoded is None:
        return None
    summary, data, load_warnings = decoded
    return _simulation_from_decoded(summary, data, load_warnings, created_at=result.created_at)


def _inferred_host_structure_id_from_sources(
    document: ProjectDocument,
    sources: Sequence[SimulationSource],
) -> UUID | None:
    """Infer a single host structure UUID when every source maps to a row on that host."""

    if not sources:
        return None
    host_ids: set[UUID] = set()
    for source in sources:
        resolved_owner = canonical_magnetic_field_owner(document, source.owner)
        if not resolved_owner.startswith(MAGNETIC_FIELD_ROW_OWNER_PREFIX):
            return None
        row_id = uuid_or_none(resolved_owner[len(MAGNETIC_FIELD_ROW_OWNER_PREFIX) :])
        row = None if row_id is None else document.magnetic_field_rows.get(row_id)
        if row is None or row.host_structure_id is None:
            return None
        host_ids.add(row.host_structure_id)
    return next(iter(host_ids)) if len(host_ids) == 1 else None


def _simulation_host_structure_id(
    document: ProjectDocument,
    data: Mapping[str, Any],
    sources: Sequence[SimulationSource],
) -> UUID | None:
    """Resolve the host structure UUID owning a stored simulation record, or ``None``."""

    recorded = uuid_or_none(data.get("host_structure_id"))
    if recorded is not None:
        return recorded
    return _inferred_host_structure_id_from_sources(document, sources)


def _extract_muon_positions(
    payloads: Sequence[Mapping[str, Any]],
) -> tuple[tuple[float, float, float], ...]:
    """Extract finite host-cell fractional muon positions from raw field result payloads."""

    positions: list[tuple[float, float, float]] = []
    for payload in payloads:
        raw_members = payload.get("members")
        member_positions: list[tuple[float, float, float]] = []
        if isinstance(raw_members, list):
            for member in raw_members:
                if not isinstance(member, Mapping):
                    continue
                pos = float_triplet_or_none(member.get("muon_position"))
                if pos is not None and all(math.isfinite(val) for val in pos):
                    member_positions.append(pos)
        if member_positions:
            positions.extend(member_positions)
            continue
        pos = float_triplet_or_none(payload.get("muon_position"))
        if pos is not None and all(math.isfinite(val) for val in pos):
            positions.append(pos)
    return tuple(positions)


def _geometry_field_label(settings: PolarisationSettings) -> str:
    if settings.geometry == "zero_field":
        return "ZF"
    prefix = "LF" if settings.geometry == "longitudinal" else "TF"
    if settings.applied_field_mT > 0.0:
        return f"{prefix} {settings.applied_field_mT:g} mT"
    return prefix


def _format_uvw(vector: tuple[float, float, float]) -> str:
    return f"[{vector[0]:g} {vector[1]:g} {vector[2]:g}]"


def _unique_column_labels(labels: Sequence[str]) -> list[str]:
    """Column-safe site labels, numbered ``_2``, ``_3``… where two would read the same."""

    unique: list[str] = []
    for index, label in enumerate(labels, start=1):
        base = _column_label(label) or f"site{index}"
        name, count = base, 1
        while name in unique:
            count += 1
            name = f"{base}_{count}"
        unique.append(name)
    return unique


def _column_label(label: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in label).strip("_")
