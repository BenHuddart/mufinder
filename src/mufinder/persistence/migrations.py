"""Load-time migrations between saved-project schema versions.

``ProjectService.load_project`` reads the manifest and every entity payload off
disk, together with the saved ``ui_state``, then passes them to
:func:`migrate_project_payloads` before it builds any domain object. Each entry
in ``_MIGRATIONS`` upgrades payloads saved at one schema version to the next,
in place, and reports which entity files it changed (and :data:`UI_STATE_KEY`
when it changed ``ui_state``) so the caller can make the next save rewrite
them. Migrations never
touch provenance: those records are history and keep the names they were
written with.

A project saved at the current version, or at a newer one, is left untouched.
A manifest without ``schema_version`` predates the field and is read as
schema 1.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
import copy
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any
from uuid import UUID, uuid4, uuid5

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import (
    CONTACT_RADIUS_DECIMALS,
    MAGNETIC_FIELD_ROW_OWNER_PREFIX,
    MAX_CONTACT_NEIGHBOURS,
    MAX_CONTACT_RADIUS_ANG,
    MIN_CONTACT_RADIUS_ANG,
    PROJECT_SCHEMA_VERSION,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    as_aware_utc,
    canonical_contact_coupling_unit,
)
from mufinder.persistence.codec import (
    float_triplet_or_none,
    int_or_none,
    parse_datetime,
    uuid_or_none,
)


EntityPayloads = dict[str, list[dict[str, Any]]]
"""Raw entity payloads keyed by entity type, as ``ProjectStore`` loads them."""

EntityKey = tuple[str, str]
"""An ``(entity_type, entity_id)`` pair naming one entity file."""

UI_STATE_KEY: EntityKey = ("ui_state", "ui_state")
"""The key a migration step reports when it changed ``ui_state``."""

MigrationStep = Callable[[dict[str, Any], EntityPayloads, dict[str, Any]], set[EntityKey]]

_SWEEP_STAGES = frozenset({"convergence_cutoff", "convergence_kpoint"})

DEFERRED_MAGNETIC_FIELD_UI_STATE_KEYS = frozenset(
    {
        "magnetic_field_form",
        "magnetic_field_workspaces",
    }
)
"""Retired Magnetic Fields ``ui_state`` keys kept until Schema 10 → 11 post-load finalization."""

RETIRED_UI_STATE_KEYS = frozenset(
    {
        "default_cut_off_energy",
        "default_cut_off_energy_method",
        "default_cut_off_energy_threshold",
        "default_cut_off_force_threshold",
        "default_cut_off_stress_threshold",
        "default_kpoint_stress_threshold",
        "_integrity_warnings",
        "downstream_show_every_relaxed_site",
        "magnetic_field_form",
        "magnetic_field_workspaces",
        "polarisation_form",
        "show_every_relaxed_site_magnetic_fields",
    }
)
"""Top-level ``ui_state`` keys that nothing reads any more.

The ``default_*`` keys copied the adopted convergence defaults, which the
project's ``recommended_*`` fields record. ``_integrity_warnings`` held what the
integrity check found at a load and was saved with the rest of the state, so the
warning came back after the problem was mended; the check now runs at each load
and its findings are never saved. ``downstream_show_every_relaxed_site`` stored
per-workflow pinned-vs-all toggles before Hyperfine Coupling, Quantum
Corrections, Magnetic Fields and Energy Barriers all moved to the Site
catalogue. ``magnetic_field_form``,
``magnetic_field_workspaces``, and ``show_every_relaxed_site_magnetic_fields``
held the pre-schema-11 Magnetic Fields form, child workspaces, and site-picker
scope before Magnetic Fields moved to durable ``SavedMagneticStructure``,
``SavedSample``, and ``MagneticFieldRow`` entities and the Site catalogue.
``polarisation_form`` held the retired standalone Polarisation page's draft form
state before Polarisation integrated as a tab inside Magnetic Fields backed by
modal configuration dialogs and durable ``muon_polarisation`` result records.
:func:`drop_retired_ui_state_keys` removes them when a project loads, whatever
its schema version (after Schema 10 → 11 post-load finalization finishes
reading legacy forms).
"""


def stored_schema_version(manifest: dict[str, Any]) -> int:
    """Return the schema version ``manifest`` was saved at."""

    return int(manifest.get("schema_version", 1))


def migrate_project_payloads(
    manifest: dict[str, Any],
    entities: EntityPayloads,
    ui_state: dict[str, Any] | None = None,
) -> set[EntityKey]:
    """Upgrade ``manifest``, ``entities`` and ``ui_state`` to ``PROJECT_SCHEMA_VERSION`` in place.

    Returns the ``(entity_type, entity_id)`` keys of every entity payload a
    migration step changed or added, plus :data:`UI_STATE_KEY` when a step
    changed ``ui_state``. The manifest's ``schema_version`` is set to the
    version the payloads now conform to.
    """

    version = stored_schema_version(manifest)
    changed: set[EntityKey] = set()
    state = ui_state if ui_state is not None else {}
    while version < PROJECT_SCHEMA_VERSION:
        changed |= _MIGRATIONS[version](manifest, entities, state)
        version += 1
    manifest["schema_version"] = version
    return changed


def drop_retired_ui_state_keys(
    ui_state: dict[str, Any],
    *,
    exclude: Collection[str] = (),
) -> set[EntityKey]:
    """Remove every :data:`RETIRED_UI_STATE_KEYS` entry from ``ui_state`` in place.

    Any key listed in ``exclude`` is left untouched for the caller to drop later
    (for example while Schema 10 -> 11 post-load finalization finishes reading
    legacy Magnetic Fields forms). Returns ``{UI_STATE_KEY}`` when a key was
    removed, so the next save rewrites ``ui_state`` without it, and an empty set
    otherwise.
    """

    if not isinstance(ui_state, dict):
        return set()
    candidates = RETIRED_UI_STATE_KEYS.difference(exclude) if exclude else RETIRED_UI_STATE_KEYS
    retired = candidates.intersection(ui_state)
    for key in retired:
        del ui_state[key]
    return {UI_STATE_KEY} if retired else set()


def _sweep_values_replace_cutoff_energies(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 1 to 2: convergence definitions keep their sweep in ``sweep_values`` only.

    Schema 1 wrote a convergence definition's configuration with both
    ``sweep_values`` and the legacy ``cutoff_energies``, and read a cutoff
    sweep from ``cutoff_energies`` first. The values that reader used become
    ``sweep_values`` and ``cutoff_energies`` is removed, for cutoff and k-point
    sweeps alike.
    """

    changed: set[EntityKey] = set()
    for payload in entities.get("calculations", []):
        if payload.get("workflow_stage") not in _SWEEP_STAGES:
            continue
        parameters = payload.get("parameters")
        if not isinstance(parameters, dict):
            continue
        configuration = parameters.get("configuration")
        if not isinstance(configuration, dict) or "cutoff_energies" not in configuration:
            continue
        legacy_values = configuration.pop("cutoff_energies")
        sweep_parameter = str(configuration.get("sweep_parameter", "cut_off_energy")).strip()
        cutoff_sweep = sweep_parameter in {"", "cut_off_energy"}
        if isinstance(legacy_values, list) and (
            cutoff_sweep or not isinstance(configuration.get("sweep_values"), list)
        ):
            configuration["sweep_values"] = legacy_values
        changed.add(("calculations", str(payload.get("id"))))
    return changed


_LEGACY_SITE_POSITION_KEYS = {
    "fractional_position": "initial_fractional_position",
    "cartesian_position": "initial_cartesian_position",
}


def _site_positions_split_initial_and_relaxed(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 2 to 3: a muon site keeps its initial and relaxed positions apart.

    Schema 2 stored the position a site was generated at as
    ``fractional_position`` / ``cartesian_position`` and never updated it when
    the site was relaxed. Those keys become ``initial_fractional_position`` /
    ``initial_cartesian_position``. A site linked to a relaxation run gains
    ``relaxed_fractional_position``, copied from that run's result
    ``muon_final_fractional_position_host`` when the result records one.
    """

    results_by_id = {str(payload.get("id")): payload for payload in entities.get("results", [])}
    results_by_run = {
        str(payload.get("calculation_run_id")): payload
        for payload in entities.get("results", [])
        if payload.get("calculation_run_id") is not None
    }
    runs_by_id = {str(payload.get("id")): payload for payload in entities.get("runs", [])}

    def relaxed_position(run_id: object) -> list[float] | None:
        run = runs_by_id.get(str(run_id))
        if run is None:
            return None
        result = results_by_id.get(str(run.get("result_id"))) or results_by_run.get(str(run_id))
        data = result.get("data") if result is not None else None
        position = (
            data.get("muon_final_fractional_position_host") if isinstance(data, dict) else None
        )
        if not isinstance(position, list) or len(position) != 3:
            return None
        try:
            return [float(value) for value in position]
        except (TypeError, ValueError):
            return None

    changed: set[EntityKey] = set()
    for payload in entities.get("sites", []):
        site_changed = False
        for legacy_key, key in _LEGACY_SITE_POSITION_KEYS.items():
            if legacy_key in payload:
                value = payload.pop(legacy_key)
                payload.setdefault(key, value)
                site_changed = True
        if payload.get("relaxed_fractional_position") is None and payload.get("relaxation_run_id"):
            position = relaxed_position(payload["relaxation_run_id"])
            if position is not None:
                payload["relaxed_fractional_position"] = position
                site_changed = True
        if site_changed:
            changed.add(("sites", str(payload.get("id"))))
    return changed


#: Magnetic Fields form-state key, result type and how its value becomes record data.
_MAGNETIC_FIELD_FORM_RESULTS: tuple[
    tuple[str, str, Callable[[object], dict[str, Any] | None]], ...
] = (
    (
        "magnetic_field_results",
        "magnetic_field",
        lambda value: (
            {"kind": str(value.get("kind", "")), "results": value["results"]}
            if isinstance(value, dict)
            and isinstance(value.get("results"), list)
            and value["results"]
            else None
        ),
    ),
    (
        "dipolar_tensor_results",
        "magnetic_dipolar_tensor",
        lambda value: {"results": value} if isinstance(value, list) and value else None,
    ),
    (
        "nuclear_relaxation_results",
        "nuclear_relaxation",
        lambda value: {"result": value} if isinstance(value, dict) and value else None,
    ),
)


def _magnetic_field_results_become_results(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 3 to 4: Magnetic Fields results become ``results`` entities.

    Schema 3 kept the Magnetic Fields page's latest field, dipolar-tensor and
    nuclear-relaxation results inline in its form state:
    ``ui_state["magnetic_field_form"]`` for the page and the ``form`` of each
    entry in ``ui_state["magnetic_field_workspaces"]``. Each non-empty value
    becomes one result entity with no ``calculation_run_id``, whose
    ``data["owner"]`` is ``"magnetic_fields"`` for the page or the workspace
    id, and its key is removed from the form.
    """

    forms: list[tuple[str, dict[str, Any]]] = []
    page_form = ui_state.get("magnetic_field_form")
    if isinstance(page_form, dict):
        forms.append(("magnetic_fields", page_form))
    workspaces = ui_state.get("magnetic_field_workspaces")
    for workspace in workspaces if isinstance(workspaces, list) else []:
        form = workspace.get("form") if isinstance(workspace, dict) else None
        owner = str(workspace.get("id", "")).strip() if isinstance(workspace, dict) else ""
        if isinstance(form, dict) and owner:
            forms.append((owner, form))

    changed: set[EntityKey] = set()
    created_at = datetime.now(UTC).isoformat()
    for owner, form in forms:
        for key, result_type, to_data in _MAGNETIC_FIELD_FORM_RESULTS:
            if key not in form:
                continue
            data = to_data(form.pop(key))
            changed.add(UI_STATE_KEY)
            if data is None:
                continue
            result_id = str(uuid4())
            entities.setdefault("results", []).append(
                {
                    "id": result_id,
                    "calculation_run_id": None,
                    "result_type": result_type,
                    "data": {"owner": owner, **data},
                    "output_files": [],
                    "derived_structure_ids": [],
                    "created_at": created_at,
                }
            )
            changed.add(("results", result_id))
    return changed


#: mu0 mu_B / (4 pi Å^3) in T per mu_B: the factor that turns muesr's raw dipolar
#: tensor, in Å^-3, into T/mu_B. ``mufinder.science.magnetic_fields`` applies the
#: same factor, ``DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3``, to new tensors.
_DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 = 1e-7 * 9.274_010_078_3e-24 / 1e-30


def _dipolar_tensors_convert_to_tesla_per_mu_b(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 4 to 5: saved dipolar tensors are converted from Å^-3 to T/mu_B.

    Schema 4 stored muesr's dipolar tensor under ``dipolar_tensor_T_per_muB``
    without converting it from Å^-3. Every 3 x 3 tensor in a
    ``magnetic_dipolar_tensor`` result is multiplied by
    :data:`_DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3`; an entry without a
    numeric 3 x 3 tensor is left as it is.
    """

    changed: set[EntityKey] = set()
    for payload in entities.get("results", []):
        if payload.get("result_type") != "magnetic_dipolar_tensor":
            continue
        data = payload.get("data")
        entries = data.get("results") if isinstance(data, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            tensor = entry.get("dipolar_tensor_T_per_muB") if isinstance(entry, dict) else None
            if not _is_numeric_3x3(tensor):
                continue
            entry["dipolar_tensor_T_per_muB"] = [
                [float(value) * _DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 for value in row]
                for row in tensor
            ]
            changed.add(("results", str(payload.get("id"))))
    return changed


def _is_numeric_3x3(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            isinstance(row, list)
            and len(row) == 3
            and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in row)
            for row in value
        )
    )


def _relaxed_structure_spins_are_read_from_job_files(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 5 to 6: relaxed structures keep their run's ``SPIN=`` values.

    The values live in each relaxation's job files, which payloads cannot
    reach, so this step changes nothing. ``ProjectService.load_project``
    recovers them for a project stored below schema 6
    (``mufinder.services.relaxed_structure_spins``).
    """

    return set()


#: Stored job statuses of schema 6 and below that became ``active``; each names the job's activity.
_ACTIVE_STATUSES = frozenset({"submitting", "queued", "running", "retrieving"})
#: Schema 6 ``failure_reason`` values; each is kept as the ``end_reason`` of an ended job.
_FAILURE_REASONS = frozenset(
    {
        "walltime",
        "out_of_memory",
        "node_failure",
        "castep_error",
        "output_unavailable",
        "interrupted",
        "submission",
    }
)


def legacy_job_state(status: object, failure_reason: object = None) -> dict[str, str | None] | None:
    """Return the schema 7 state of a job stored at schema 6 with ``status`` and ``failure_reason``.

    The result holds ``status`` (``defined``, ``active``, ``completed`` or
    ``ended``), ``activity`` (the old status of an active job, else ``None``)
    and ``end_reason`` (else ``None``). A stopped or failed job keeps its
    failure reason; one with none, or with a value schema 6 did not know, ended
    for an ``unknown`` reason. A cancelled job ended because it was
    ``cancelled``. ``None`` means ``status`` is not a schema 6 status, and the
    job is left as it is.
    """

    if status in {"defined", "completed"}:
        return {"status": str(status), "activity": None, "end_reason": None}
    if status in _ACTIVE_STATUSES:
        return {"status": "active", "activity": str(status), "end_reason": None}
    if status == "cancelled":
        return {"status": "ended", "activity": None, "end_reason": "cancelled"}
    if status in {"stopped", "failed"}:
        reason = failure_reason if failure_reason in _FAILURE_REASONS else "unknown"
        return {"status": "ended", "activity": None, "end_reason": str(reason)}
    return None


def _job_states_collapse_to_four(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 6 to 7: a job stores one of four states, with its activity or end reason.

    Schema 6 stored nine job statuses and a ``failure_reason``. Each job
    payload's ``status``, ``activity`` and ``end_reason`` are set by
    :func:`legacy_job_state` and ``failure_reason`` is removed. A run stores
    no activity or reason, so only its ``status`` is rewritten. A payload with
    no status, or one schema 6 did not know, is left as it is.
    """

    changed: set[EntityKey] = set()
    for payload in entities.get("jobs", []):
        state = legacy_job_state(payload.get("status"), payload.get("failure_reason"))
        if state is None:
            continue
        payload.pop("failure_reason", None)
        payload.update(state)
        changed.add(("jobs", str(payload.get("id"))))
    for payload in entities.get("runs", []):
        state = legacy_job_state(payload.get("status"))
        if state is None:
            continue
        payload["status"] = state["status"]
        changed.add(("runs", str(payload.get("id"))))
    return changed


UEP_ANALYSIS_STATES_KEY = "uep_analysis_states"
"""The ``ui_state`` key of the UEP analysis window's state of each source job."""

_UEP_SEARCH_SETTING_KEYS = (
    "gw_factor",
    "batch_count",
    "batch_min_muon_muon",
    "batch_min_muon_atom",
    "batch_max_attempts",
    "batch_optimization_tolerance_ev",
    "batch_max_steps",
)

_UEP_SEARCH_KEYS = frozenset({"batch_results", "batch_summary_data", "batch_summary_text"})

RETIRED_UEP_STATE_KEYS = frozenset(
    {
        # The retired summary, point-probe, line and plane pages.
        "probe_point",
        "latest_probe",
        "probe_output",
        "line_start",
        "line_end",
        "line_points",
        "line_sample",
        "line_data",
        "plane_origin",
        "plane_x",
        "plane_y",
        "plane_points_x",
        "plane_points_y",
        "plane_sample",
        "plane_data",
        # A potential grid kept inline, the retired clustering window, and what
        # older windows saved of their statuses and sliders.
        "potential_grid",
        "clustering_window_state",
        "batch_zpe_completed",
        "isosurface_slider_value",
        "isosurface_status_text",
        "isosurface_status_kind",
        "slice_status_text",
        "slice_status_kind",
    }
)
"""Keys of a UEP analysis state that schema 8 drops: nothing reads them."""

_UEP_LAYER_DROPPED_KEYS = frozenset({"mesh", "status_text", "status_kind"})
_UEP_PLANE_DROPPED_KEYS = frozenset({"sample", "status_text", "status_kind"})

UEP_POTENTIAL_GRID_RESULT_TYPE = "uep_potential_grid"
"""The result type older builds stored the full-cell UEP potential grid as."""

UEP_BATCH_SEARCH_RESULT_TYPE = "uep_batch_search"
"""The result type of a stored UEP batch search (``mufinder.services.uep_results``)."""


def _uep_state_understood(state: object) -> bool:
    """Whether :func:`_uep_batch_searches_become_results` can move ``state`` whole."""

    if not isinstance(state, dict):
        return False
    results = state.get("batch_results")
    if results is not None and not (
        isinstance(results, list) and all(isinstance(entry, dict) for entry in results)
    ):
        return False
    summary = state.get("batch_summary_data")
    if summary is not None and not isinstance(summary, dict):
        return False
    text = state.get("batch_summary_text")
    if text is not None and not isinstance(text, str):
        return False
    layers = state.get("isosurface_layers")
    if layers is not None and not isinstance(layers, list):
        return False
    planes = state.get("slice_planes")
    if planes is not None and not isinstance(planes, list):
        return False
    mesh = state.get("isosurface_mesh")
    return mesh is None or isinstance(mesh, dict)


def _uep_display_state(state: dict[str, Any]) -> dict[str, Any]:
    """``state`` without its search, retired keys, meshes and slice samples."""

    display = {
        key: value
        for key, value in state.items()
        if key not in _UEP_SEARCH_KEYS and key not in RETIRED_UEP_STATE_KEYS
    }
    if isinstance(display.get("isosurface_layers"), list):
        display["isosurface_layers"] = [
            (
                {k: v for k, v in layer.items() if k not in _UEP_LAYER_DROPPED_KEYS}
                if isinstance(layer, dict)
                else layer
            )
            for layer in display["isosurface_layers"]
        ]
    if isinstance(display.get("slice_planes"), list):
        display["slice_planes"] = [
            (
                {k: v for k, v in plane.items() if k not in _UEP_PLANE_DROPPED_KEYS}
                if isinstance(plane, dict)
                else plane
            )
            for plane in display["slice_planes"]
        ]
    mesh = display.get("isosurface_mesh")
    if isinstance(mesh, dict):
        # The level is all a window reads of a single saved mesh.
        display["isosurface_mesh"] = {"level_ev": mesh.get("level_ev")}
    return display


def _uep_batch_searches_become_results(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 7 to 8: UEP batch searches become results; the potential grid is not stored.

    The step is :func:`move_uep_searches_to_results`, which loading also runs at
    every schema version.
    """

    return move_uep_searches_to_results(entities, ui_state)


def move_uep_searches_to_results(
    entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Move UEP batch searches kept in ``ui_state`` into results, in place.

    Schema 7 kept each UEP source job's batch search in its analysis state,
    ``ui_state["uep_analysis_states"][job_id]``: ``batch_results``,
    ``batch_summary_data`` and ``batch_summary_text``, beside the form's search
    settings. Every state with results becomes one ``uep_batch_search`` result whose
    ``data`` holds ``source_job_id``, ``settings`` (the form values and ``gw_factor``,
    which the state keeps too), ``results``, ``grouping`` and ``log``, moved as they
    were; its ``calculation_run_id`` is the job's latest run, or ``None``. Records
    are created in the order of the states. The three keys leave every state, with
    :data:`RETIRED_UEP_STATE_KEYS`, the isosurface meshes and the slice samples.
    Every ``uep_potential_grid`` result is removed.

    A build from before schema 8 reads and writes searches in the state only, and
    keeps the manifest's schema version, so loading runs this at every version. A
    ``uep_batch_search`` record already stored for a job whose state holds a search
    is replaced under its id by that later search. An empty ``batch_results`` never
    removes a record: such a build writes one whenever its window closes, as it does
    not read the record, so a search it discarded comes back here rather than one it
    never showed being lost. Run again on its own output, it changes nothing. A state it does not understand (see
    :func:`_uep_state_understood`) is left as it is. The move is made on copies and
    applied only once every state has been read.

    Returns the keys of the result payloads added or replaced, and
    :data:`UI_STATE_KEY` when ``ui_state`` changed.
    """

    changed: set[EntityKey] = set()
    results = entities.setdefault("results", [])
    states = ui_state.get(UEP_ANALYSIS_STATES_KEY)
    if not isinstance(states, dict):
        states = {}

    # A build from before schema 8 may have saved a search over one this step moved
    # earlier; the state's search is the later one and takes the record's place.
    stored = {
        str(payload["data"].get("source_job_id")): str(payload.get("id"))
        for payload in results
        if isinstance(payload, dict)
        and payload.get("result_type") == UEP_BATCH_SEARCH_RESULT_TYPE
        and isinstance(payload.get("data"), dict)
    }
    latest_run: dict[str, tuple[int, str]] = {}
    for run in entities.get("runs", []):
        if not isinstance(run, dict):
            continue
        job_id = str(run.get("job_id"))
        try:
            index = int(run.get("run_index", 0))
        except (TypeError, ValueError):
            index = 0
        if job_id not in latest_run or index > latest_run[job_id][0]:
            latest_run[job_id] = (index, str(run.get("id")))

    created = datetime.now(UTC)
    new_states = dict(states)
    new_results: list[dict[str, Any]] = []
    for job_id, state in states.items():
        if not _uep_state_understood(state):
            continue
        display = _uep_display_state(state)
        search = state.get("batch_results")
        if search:
            run = latest_run.get(str(job_id))
            new_results.append(
                {
                    "id": stored.get(str(job_id)) or str(uuid4()),
                    "calculation_run_id": None if run is None else run[1],
                    "result_type": UEP_BATCH_SEARCH_RESULT_TYPE,
                    "data": {
                        "source_job_id": str(job_id),
                        "settings": {
                            key: state[key] for key in _UEP_SEARCH_SETTING_KEYS if key in state
                        },
                        "results": search,
                        "grouping": state.get("batch_summary_data"),
                        "log": state.get("batch_summary_text") or "",
                    },
                    "output_files": [],
                    "derived_structure_ids": [],
                    "created_at": (created + timedelta(microseconds=len(new_results))).isoformat(),
                }
            )
        if display != state:
            new_states[job_id] = display

    if new_states != states:
        ui_state[UEP_ANALYSIS_STATES_KEY] = new_states
        changed.add(UI_STATE_KEY)
    replaced = {payload["id"] for payload in new_results}
    results[:] = [
        payload
        for payload in results
        if not (
            isinstance(payload, dict)
            and (
                payload.get("result_type") == UEP_POTENTIAL_GRID_RESULT_TYPE
                or payload.get("id") in replaced
            )
        )
    ]
    results.extend(new_results)
    changed |= {("results", payload["id"]) for payload in new_results}
    return changed


LEGACY_ANALYSIS_WORKSPACES_KEY = "relaxation_analysis_workspaces"
"""``ui_state`` key schema 8 stored relaxation-analysis workspaces under."""

LEGACY_MUON_SITES_SUMMARY_KEY = "muon_sites_summary_snapshots"
"""``ui_state`` key schema 8 stored pinned Muon Sites summary snapshots under."""

RELAXATION_ANALYSIS_VIEW_STATES_KEY = "relaxation_analysis_view_states"
"""``ui_state`` key holding display-only view state for each analysis workspace."""

ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY = "active_relaxation_analysis_workspace_id"
"""``ui_state`` key (if present) naming the active relaxation-analysis workspace."""

LEGACY_WORKSPACE_ID_NAMESPACE = UUID("6e8b9f7a-4b4e-4b2f-9b8a-1f2c3d4e5f6a")
"""Fixed UUID namespace for deterministically remapping non-UUID legacy workspace ids."""


def workspace_uuid_from_raw(raw_id: object, *, allow_blank: bool = True) -> UUID | None:
    """Resolve a workspace id to a canonical UUID.

    Valid UUID strings parse directly; non-UUID non-blank strings map
    deterministically via ``uuid5`` under :data:`LEGACY_WORKSPACE_ID_NAMESPACE`.
    When ``allow_blank`` is true (load-time migration), missing or blank ids
    receive a fresh ``uuid4``; when false, explicitly blank or non-string ids
    return ``None``.
    """

    if isinstance(raw_id, UUID):
        return raw_id
    if isinstance(raw_id, str):
        cleaned = raw_id.strip()
        if not cleaned:
            return uuid4() if allow_blank else None
        try:
            return UUID(cleaned)
        except ValueError:
            return uuid5(LEGACY_WORKSPACE_ID_NAMESPACE, cleaned)
    return uuid4() if allow_blank else None


def extract_workspace_view_state(workspace: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the display-only view state of ``workspace``, or ``None`` when all default."""

    show_shifted = bool(workspace.get("show_shifted_positions", False))
    raw_viewer = workspace.get("viewer_state")
    viewer_state = copy.deepcopy(dict(raw_viewer)) if isinstance(raw_viewer, Mapping) else {}
    raw_displacement = workspace.get("displacement_state")
    displacement_state = (
        copy.deepcopy(dict(raw_displacement)) if isinstance(raw_displacement, Mapping) else {}
    )
    if not (show_shifted or viewer_state or displacement_state):
        return None
    return {
        "show_shifted_positions": show_shifted,
        "viewer_state": viewer_state,
        "displacement_state": displacement_state,
    }


def _valid_iso_datetime(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = parse_datetime(value)
    except ValueError:
        return None
    return as_aware_utc(parsed).isoformat() if parsed is not None else None


def _resolve_legacy_workspace_ref(
    value: object,
    entity_ids: set[str],
    id_remap: dict[str, str],
) -> str | None:
    """Resolve a workspace reference to a canonical UUID in ``entity_ids`` if remapped."""

    if not isinstance(value, str):
        return None
    mapped = id_remap.get(value) or id_remap.get(value.strip())
    if mapped is not None:
        return mapped if mapped != value else None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned in entity_ids:
        return cleaned if cleaned != value else None
    try:
        canonical = str(UUID(cleaned))
    except ValueError:
        candidate = str(uuid5(LEGACY_WORKSPACE_ID_NAMESPACE, cleaned))
        return candidate if candidate in entity_ids else None
    return canonical if canonical in entity_ids and canonical != value else None


def _has_grouping(workspace: Mapping[str, Any]) -> bool:
    """Return whether an ``analysis_workspaces`` payload holds clusters."""

    clustering = workspace.get("clustering")
    result = clustering.get("result") if isinstance(clustering, Mapping) else None
    clusters = result.get("clusters") if isinstance(result, Mapping) else None
    return isinstance(clusters, list) and bool(clusters)


def _is_usable_summary_snapshot(value: object, workspace_ids: Collection[str] = ()) -> bool:
    """Return whether ``value`` has the minimal mapping structure of a summary pin.

    A schema 9 pin holds its ``sites`` list; from schema 10 a pin holds no
    sites and is usable while it names one of ``workspace_ids``, the grouped
    analyses.
    """

    if not isinstance(value, dict):
        return False
    workspace_id = value.get("workspace_id")
    return isinstance(value.get("sites"), list) or (
        isinstance(workspace_id, str) and workspace_id.strip() in workspace_ids
    )


def _merged_workspace_view_state(
    entry: Mapping[str, Any],
    existing_view: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge view-state fields from a legacy ``entry`` over ``existing_view``."""

    base = dict(existing_view) if isinstance(existing_view, Mapping) else {}
    merged: dict[str, Any] = {
        "show_shifted_positions": bool(base.get("show_shifted_positions", False)),
        "viewer_state": (
            copy.deepcopy(dict(base["viewer_state"]))
            if isinstance(base.get("viewer_state"), Mapping)
            else {}
        ),
        "displacement_state": (
            copy.deepcopy(dict(base["displacement_state"]))
            if isinstance(base.get("displacement_state"), Mapping)
            else {}
        ),
    }
    if "show_shifted_positions" in entry and isinstance(entry["show_shifted_positions"], bool):
        merged["show_shifted_positions"] = entry["show_shifted_positions"]
    if "viewer_state" in entry and isinstance(entry["viewer_state"], Mapping):
        merged["viewer_state"] = copy.deepcopy(dict(entry["viewer_state"]))
    if "displacement_state" in entry and isinstance(entry["displacement_state"], Mapping):
        merged["displacement_state"] = copy.deepcopy(dict(entry["displacement_state"]))
    return extract_workspace_view_state(merged)


def _analysis_workspaces_and_summary_become_durable(
    manifest: dict[str, Any], entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 8 to 9: relaxation-analysis workspaces and Muon Sites summary become durable.

    The step is :func:`move_analysis_workspaces_and_summary`, which loading also
    runs at every schema version.
    """

    return move_analysis_workspaces_and_summary(manifest, entities, ui_state)


def move_analysis_workspaces_and_summary(
    manifest: dict[str, Any], entities: EntityPayloads, ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Move relaxation-analysis workspaces and summary pins out of ``ui_state``, in place.

    Schema 8 kept relaxation-analysis workspaces in
    ``ui_state["relaxation_analysis_workspaces"]`` and pinned Muon Sites summary
    snapshots in ``ui_state["muon_sites_summary_snapshots"]``. Each workspace
    becomes one ``entities/analysis_workspaces/<id>.json`` payload carrying its
    scientific fields (preserving tab ``position`` order), while display-only
    view state (``show_shifted_positions``, ``viewer_state``,
    ``displacement_state``) moves to ``ui_state["relaxation_analysis_view_states"]``.
    When a durable workspace already exists for an id, fields omitted or
    malformed in the legacy entry preserve the existing durable values and view
    state. Absent or blank charge states default to ``positive_muon``.
    Each pinned summary snapshot moves into ``manifest["muon_sites_summary"]``
    without overwriting any valid mapping already present for that charge state
    (recovering malformed entries from legacy state). Both legacy ``ui_state``
    keys are removed when understood.

    Non-UUID legacy workspace ids are deterministically mapped via ``uuid5``
    (blank/missing ids get ``uuid4``), and matching ``workspace_id`` references
    in ``muon_sites_summary``, ``relaxation_analysis_view_states`` and
    ``active_relaxation_analysis_workspace_id`` are updated against the full set
    of durable workspace ids (including workspaces already migrated earlier).

    A build from before schema 9 keeps the manifest's schema version and writes
    workspaces and pins in ``ui_state`` only, so loading runs this at every
    version. An empty legacy workspace list never deletes existing durable
    workspaces. Run again on its own output, it changes nothing.

    Returns the keys of the workspace entity payloads added or replaced, and
    :data:`UI_STATE_KEY` when ``ui_state`` changed.
    """

    has_ui_state = isinstance(ui_state, dict)
    changed: set[EntityKey] = set()
    id_remap: dict[str, str] = {}

    if has_ui_state and LEGACY_ANALYSIS_WORKSPACES_KEY in ui_state:
        raw_workspaces = ui_state[LEGACY_ANALYSIS_WORKSPACES_KEY]
        if isinstance(raw_workspaces, list):
            existing_list = entities.get("analysis_workspaces", [])
            existing_by_id = {
                str(payload["id"]): payload
                for payload in existing_list
                if isinstance(payload, dict) and payload.get("id")
            }
            existing_positions = [
                int(payload["position"])
                for payload in existing_by_id.values()
                if isinstance(payload.get("position"), int)
                and not isinstance(payload.get("position"), bool)
            ]
            next_position = (max(existing_positions) + 1) if existing_positions else 0

            raw_view_states = ui_state.get(RELAXATION_ANALYSIS_VIEW_STATES_KEY)
            view_states = dict(raw_view_states) if isinstance(raw_view_states, dict) else {}
            view_states_changed = False

            new_entities_by_id: dict[str, dict[str, Any]] = {}
            created = datetime.now(UTC)
            added_count = 0

            for entry in raw_workspaces:
                if not isinstance(entry, dict):
                    continue
                raw_id = entry.get("id")
                ws_uuid = workspace_uuid_from_raw(raw_id, allow_blank=True)
                assert ws_uuid is not None
                ws_id_str = str(ws_uuid)
                if isinstance(raw_id, str) and raw_id.strip() and raw_id != ws_id_str:
                    id_remap[raw_id] = ws_id_str
                    id_remap[raw_id.strip()] = ws_id_str

                base_entity = new_entities_by_id.get(ws_id_str) or existing_by_id.get(ws_id_str)
                if ws_id_str in new_entities_by_id:
                    position = int(new_entities_by_id[ws_id_str]["position"])
                elif (
                    base_entity is not None
                    and isinstance(base_entity.get("position"), int)
                    and not isinstance(base_entity.get("position"), bool)
                ):
                    position = int(base_entity["position"])
                else:
                    position = next_position
                    next_position += 1

                created_at = _valid_iso_datetime(entry.get("created_at"))
                if created_at is None and base_entity is not None:
                    created_at = _valid_iso_datetime(base_entity.get("created_at"))
                if created_at is None:
                    created_at = (created + timedelta(microseconds=added_count)).isoformat()
                    added_count += 1

                raw_name = entry.get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    name = raw_name.strip()
                elif (
                    base_entity is not None
                    and isinstance(base_entity.get("name"), str)
                    and base_entity["name"].strip()
                ):
                    name = base_entity["name"].strip()
                else:
                    name = "Relaxation analysis"

                raw_charge = entry.get("charge_state")
                if isinstance(raw_charge, str) and raw_charge.strip():
                    charge_state = raw_charge.strip()
                elif (
                    base_entity is not None
                    and isinstance(base_entity.get("charge_state"), str)
                    and base_entity["charge_state"].strip()
                ):
                    charge_state = base_entity["charge_state"].strip()
                else:
                    charge_state = POSITIVE_MUON_CHARGE_STATE

                if "host_structure_id" in entry:
                    raw_host = entry["host_structure_id"]
                    host_uuid = uuid_or_none(raw_host)
                    if host_uuid is not None:
                        host_structure_id: str | None = str(host_uuid)
                    elif raw_host is None or (isinstance(raw_host, str) and not raw_host.strip()):
                        host_structure_id = None
                    elif base_entity is not None:
                        existing_host = uuid_or_none(base_entity.get("host_structure_id"))
                        host_structure_id = None if existing_host is None else str(existing_host)
                    else:
                        host_structure_id = None
                elif base_entity is not None:
                    existing_host = uuid_or_none(base_entity.get("host_structure_id"))
                    host_structure_id = None if existing_host is None else str(existing_host)
                else:
                    host_structure_id = None

                if "job_ids" in entry and isinstance(entry["job_ids"], list):
                    parsed_jobs = [
                        str(job_id)
                        for job_id in map(uuid_or_none, entry["job_ids"])
                        if job_id is not None
                    ]
                    if parsed_jobs or not entry["job_ids"]:
                        job_ids = parsed_jobs
                    elif base_entity is not None and isinstance(base_entity.get("job_ids"), list):
                        job_ids = [
                            str(job_id)
                            for job_id in map(uuid_or_none, base_entity["job_ids"])
                            if job_id is not None
                        ]
                    else:
                        job_ids = []
                elif base_entity is not None and isinstance(base_entity.get("job_ids"), list):
                    job_ids = [
                        str(job_id)
                        for job_id in map(uuid_or_none, base_entity["job_ids"])
                        if job_id is not None
                    ]
                else:
                    job_ids = []

                if "clustering" in entry and isinstance(entry["clustering"], dict):
                    clustering = copy.deepcopy(entry["clustering"])
                elif base_entity is not None and isinstance(base_entity.get("clustering"), dict):
                    clustering = copy.deepcopy(base_entity["clustering"])
                else:
                    clustering = {}

                new_entities_by_id[ws_id_str] = {
                    "id": ws_id_str,
                    "name": name,
                    "charge_state": charge_state,
                    "host_structure_id": host_structure_id,
                    "job_ids": job_ids,
                    "clustering": clustering,
                    "position": position,
                    "created_at": created_at,
                }

                alias_keys = (
                    [alias for alias in (raw_id, raw_id.strip()) if alias and alias != ws_id_str]
                    if isinstance(raw_id, str)
                    else []
                )
                existing_view = view_states.get(ws_id_str)
                if existing_view is None:
                    for alias in alias_keys:
                        if alias in view_states:
                            existing_view = view_states[alias]
                            break
                merged_view = _merged_workspace_view_state(entry, existing_view)
                for alias in alias_keys:
                    if alias in view_states:
                        del view_states[alias]
                        view_states_changed = True
                if merged_view is not None:
                    if view_states.get(ws_id_str) != merged_view:
                        view_states[ws_id_str] = merged_view
                        view_states_changed = True
                elif ws_id_str in view_states:
                    del view_states[ws_id_str]
                    view_states_changed = True

            if new_entities_by_id:
                workspaces_entities = entities.setdefault("analysis_workspaces", [])
                workspaces_entities[:] = [
                    payload
                    for payload in workspaces_entities
                    if not (
                        isinstance(payload, dict)
                        and str(payload.get("id", "")) in new_entities_by_id
                    )
                ]
                workspaces_entities.extend(new_entities_by_id.values())
                changed |= {("analysis_workspaces", ws_id) for ws_id in new_entities_by_id}

            if view_states_changed:
                if view_states:
                    ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] = view_states
                else:
                    ui_state.pop(RELAXATION_ANALYSIS_VIEW_STATES_KEY, None)

            ui_state.pop(LEGACY_ANALYSIS_WORKSPACES_KEY, None)
            changed.add(UI_STATE_KEY)

    if has_ui_state and LEGACY_MUON_SITES_SUMMARY_KEY in ui_state:
        raw_snapshots = ui_state[LEGACY_MUON_SITES_SUMMARY_KEY]
        if isinstance(raw_snapshots, dict):
            manifest_summary = manifest.get("muon_sites_summary")
            merged = dict(manifest_summary) if isinstance(manifest_summary, dict) else {}
            summary_changed = False
            # A pin without sites shows nothing unless its analysis holds a grouping.
            known_workspaces = {
                str(payload["id"]).strip()
                for payload in entities.get("analysis_workspaces", [])
                if isinstance(payload, dict) and payload.get("id") and _has_grouping(payload)
            }
            for charge_state, snapshot in raw_snapshots.items():
                key = str(charge_state)
                if _is_usable_summary_snapshot(merged.get(key), known_workspaces) or not isinstance(
                    snapshot, dict
                ):
                    continue
                if isinstance(merged.get(key), dict) and not _is_usable_summary_snapshot(
                    snapshot, known_workspaces
                ):
                    continue
                merged[key] = copy.deepcopy(snapshot)
                summary_changed = True
            if summary_changed:
                manifest["muon_sites_summary"] = merged
            ui_state.pop(LEGACY_MUON_SITES_SUMMARY_KEY, None)
            changed.add(UI_STATE_KEY)

    entity_ids = {
        str(payload["id"])
        for payload in entities.get("analysis_workspaces", [])
        if isinstance(payload, dict) and payload.get("id")
    }
    if entity_ids or id_remap:
        manifest_summary = manifest.get("muon_sites_summary")
        if isinstance(manifest_summary, dict):
            for snapshot in manifest_summary.values():
                if isinstance(snapshot, dict):
                    mapped = _resolve_legacy_workspace_ref(
                        snapshot.get("workspace_id"), entity_ids, id_remap
                    )
                    if mapped is not None:
                        snapshot["workspace_id"] = mapped

        if has_ui_state:
            raw_view_states = ui_state.get(RELAXATION_ANALYSIS_VIEW_STATES_KEY)
            if isinstance(raw_view_states, dict):
                remapped_views: dict[str, Any] = {}
                views_changed = False
                for key, value in raw_view_states.items():
                    mapped = _resolve_legacy_workspace_ref(key, entity_ids, id_remap)
                    if mapped is not None:
                        remapped_views.setdefault(mapped, value)
                        views_changed = True
                    else:
                        remapped_views[key] = value
                if views_changed:
                    ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] = remapped_views
                    changed.add(UI_STATE_KEY)

            mapped_active = _resolve_legacy_workspace_ref(
                ui_state.get(ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY), entity_ids, id_remap
            )
            if mapped_active is not None:
                ui_state[ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY] = mapped_active
                changed.add(UI_STATE_KEY)

    return changed


#: Keys a stored Muon Sites summary pin keeps from schema 10: which analysis is
#: pinned, on which host, and the header an exported summary CIF starts with.
SUMMARY_PIN_KEYS = (
    "charge_state",
    "workspace_id",
    "workspace_name",
    "host_structure_id",
    "grouping",
)


def _summary_pins_name_their_analysis(
    manifest: dict[str, Any], _entities: EntityPayloads, _ui_state: dict[str, Any]
) -> set[EntityKey]:
    """Schema 9 to 10: a summary pin names its analysis; the sites become records.

    Schema 9 stored each pin in ``manifest["muon_sites_summary"]`` with a frozen
    copy of the analysis's sites (``sites``). From schema 10 every distinct site
    is a durable ``entities/stopping_sites/<id>.json`` record and the pinned
    analysis's records carry ``pinned``, so a pin keeps only
    :data:`SUMMARY_PIN_KEYS` and its ``sites`` copy is dropped. The records
    themselves, and their ``pinned`` flags, are built when the project loads by
    ``mufinder.services.stopping_sites.reconcile_stopping_sites``, which reads
    the whole document (relaxation jobs, runs and results) and so runs on the
    decoded project rather than here; it also drops a pin whose analysis is
    gone or holds no grouping. The manifest is rewritten by the schema upgrade
    itself, so no entity key is reported.
    """

    summary = manifest.get("muon_sites_summary")
    if not isinstance(summary, dict):
        return set()
    for charge_state, pin in list(summary.items()):
        if isinstance(pin, dict):
            summary[charge_state] = {key: pin[key] for key in SUMMARY_PIN_KEYS if key in pin}
    return set()


_MAGNETIC_FIELD_FORM_KEY = "magnetic_field_form"
_MAGNETIC_FIELD_WORKSPACES_KEY = "magnetic_field_workspaces"
_MAGNETIC_FIELD_PAGE_OWNER = "magnetic_fields"
_MAGNETIC_FIELD_OWNED_RESULT_TYPES = frozenset(
    {"magnetic_field", "magnetic_dipolar_tensor", "nuclear_relaxation"}
)
_SAMPLE_SHAPE_NAMES: dict[str, str] = {
    "sphere": "Sphere",
    "infinite_plate": "Infinite plate",
    "ellipsoid": "Ellipsoid",
    "rectangular_prism": "Rectangular prism",
    "image_plate": "Plate from photo",
    "voxel_grid": "Voxel grid",
}
_SAMPLE_DEFAULT_PAYLOAD: dict[str, Any] = {
    "shape": "none",
    "semi_axes": [1.0, 1.0, 1.0],
    "prism_lengths": [1.0, 1.0, 1.0],
    "plate_normal_axis": "c",
    "rotation": None,
    "normal_hkl": None,
    "in_plane_uvw": None,
    "voxels": None,
    "voxel_spacing": [1.0, 1.0, 1.0],
    "plate_mask": None,
    "plate_size": [1.0, 1.0],
    "plate_thickness": 0.1,
    "photo": None,
}
_SAMPLE_KNOWN_KEYS = frozenset(_SAMPLE_DEFAULT_PAYLOAD)
_RELAXED_STOPPING_ORIGINS = frozenset(
    {STOPPING_SITE_CLUSTER_ORIGIN, STOPPING_SITE_SINGLE_RELAXATION_ORIGIN}
)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _finite_triplet(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(isinstance(item, bool) for item in value):
        return None
    triplet = float_triplet_or_none(value)
    if triplet is None or not all(math.isfinite(item) for item in triplet):
        return None
    return triplet


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _is_built_model_payload(payload: object) -> bool:
    return isinstance(payload, dict) and isinstance(payload.get("components"), list)


def _nonempty_magnetic_structure(payload: object) -> bool:
    if not isinstance(payload, dict) or not payload:
        return False
    if payload.get("source") == "host_spins":
        return True
    components = payload.get("components")
    if isinstance(components, list):
        return len(components) > 0
    moments = payload.get("moments")
    if isinstance(moments, list):
        for entry in moments:
            if not isinstance(entry, dict):
                continue
            vec = _finite_triplet(entry.get("vector"))
            if vec is not None and any(abs(component) > 1e-12 for component in vec):
                return True
    prop = _finite_triplet(payload.get("propagation_vector"))
    return prop is not None and any(abs(component) > 1e-12 for component in prop)


def _host_scalar_spins_payload(properties: Mapping[str, Any]) -> dict[str, Any] | None:
    raw_spins = properties.get("atomic_spins", properties.get("initial_magnetic_moments"))
    if not isinstance(raw_spins, list):
        return None
    has_nonzero = any(
        (val := _finite_float(item)) is not None and abs(val) > 1e-12 for item in raw_spins
    )
    if not has_nonzero:
        return None
    payload: dict[str, Any] = {"source": "host_spins"}
    if "atomic_spins" in properties:
        payload["atomic_spins"] = copy.deepcopy(properties["atomic_spins"])
    else:
        payload["initial_magnetic_moments"] = copy.deepcopy(properties["initial_magnetic_moments"])
    if "propagation_vector" in properties:
        payload["propagation_vector"] = copy.deepcopy(properties["propagation_vector"])
    return payload


def _magnetic_structure_source_stem(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return ""
    raw_source = metadata.get("source_file") or metadata.get("mcif_path")
    if not isinstance(raw_source, str) or not raw_source.strip():
        return ""
    text = raw_source.strip()
    path = PureWindowsPath(text) if "\\" in text else PurePosixPath(text)
    return path.stem.strip()


def _unique_casefold_name(base: str, taken: set[str], *, fallback: str) -> str:
    cleaned = base.strip() or fallback
    if cleaned.casefold() not in taken:
        taken.add(cleaned.casefold())
        return cleaned
    number = 2
    while f"{cleaned} {number}".casefold() in taken:
        number += 1
    candidate = f"{cleaned} {number}"
    taken.add(candidate.casefold())
    return candidate


def _normalize_legacy_sample_payload(form: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    raw_shape = str(form.get("demag_shape", "")).strip().lower()
    if raw_shape in {"", "none", "no_demag", "off"}:
        return None
    raw_sample = form.get("demag_sample")
    sample_dict = raw_sample if isinstance(raw_sample, dict) else {}
    if raw_shape in {"plate", "infinite_plate"}:
        # Both "plate" and "infinite_plate" were emitted by the simple c-normal plate radio
        # in schema 10 (with demag_sample ignored), so ignore stale advanced demag_sample fields.
        payload = copy.deepcopy(_SAMPLE_DEFAULT_PAYLOAD)
        payload["shape"] = "infinite_plate"
        return _SAMPLE_SHAPE_NAMES["infinite_plate"], payload
    if raw_shape == "sphere":
        payload = copy.deepcopy(_SAMPLE_DEFAULT_PAYLOAD)
        payload["shape"] = "sphere"
        return _SAMPLE_SHAPE_NAMES["sphere"], payload
    if raw_shape == "advanced":
        advanced_shape = str(sample_dict.get("shape", "")).strip().lower()
        shape = "infinite_plate" if advanced_shape == "plate" else advanced_shape
    else:
        shape = raw_shape
    friendly = _SAMPLE_SHAPE_NAMES.get(shape)
    if friendly is None:
        return None
    payload = copy.deepcopy(_SAMPLE_DEFAULT_PAYLOAD)
    payload["shape"] = shape
    if shape == "infinite_plate":
        for key in ("plate_normal_axis", "rotation", "normal_hkl", "in_plane_uvw"):
            if key in sample_dict:
                payload[key] = copy.deepcopy(sample_dict[key])
    elif shape != "sphere":
        for key in _SAMPLE_KNOWN_KEYS:
            if key != "shape" and key in sample_dict:
                payload[key] = copy.deepcopy(sample_dict[key])
    return friendly, payload


def _periodic_fractional_close(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    *,
    atol: float = 1e-5,
) -> bool:
    for a, b in zip(left, right, strict=True):
        diff = abs((a - b + 0.5) % 1.0 - 0.5)
        if diff > atol:
            return False
    return True


def _match_stopping_site_payload(
    raw_site: Mapping[str, Any],
    stopping_sites: list[dict[str, Any]],
    *,
    host_id_str: str | None,
) -> dict[str, Any] | None:
    source = str(raw_site.get("source", "")).strip()
    if source in {"custom", "uep_clustering"}:
        # UEP selections defer StoppingSite binding to post-reconciliation finalization so
        # position-aware ranking in services.stopping_sites handles reused UEP indices.
        return None
    fractional = _finite_triplet(raw_site.get("fractional_position"))
    properties = raw_site.get("properties")
    props = properties if isinstance(properties, Mapping) else {}

    def _same_host(candidate: dict[str, Any]) -> bool:
        if host_id_str is None:
            return True
        c_host = uuid_or_none(candidate.get("host_structure_id"))
        return c_host is None or str(c_host) == host_id_str

    candidates = [
        item
        for item in stopping_sites
        if isinstance(item, dict) and item.get("id") and _same_host(item)
    ]
    if not candidates:
        return None

    relaxed_sites = [
        item for item in candidates if item.get("origin_kind") in _RELAXED_STOPPING_ORIGINS
    ]
    if not relaxed_sites:
        return None
    cluster = props.get("cluster") if isinstance(props.get("cluster"), Mapping) else {}
    workspace = props.get("workspace") if isinstance(props.get("workspace"), Mapping) else {}
    rep_job = uuid_or_none(cluster.get("representative_job_id"))
    ws_id = uuid_or_none(workspace.get("id"))
    if rep_job is not None:
        rep_job_str = str(rep_job)
        if ws_id is not None:
            ws_str = str(ws_id)
            for item in relaxed_sites:
                if (
                    str(uuid_or_none(item.get("workspace_id")) or "") == ws_str
                    and str(uuid_or_none(item.get("representative_job_id")) or "") == rep_job_str
                ):
                    return item
        job_matches = [
            item
            for item in relaxed_sites
            if str(uuid_or_none(item.get("representative_job_id")) or "") == rep_job_str
        ]
        if job_matches:
            job_matches.sort(
                key=lambda item: (
                    not bool(item.get("pinned")),
                    bool(str(item.get("stale_reason", "")).strip()),
                    str(item.get("id", "")),
                )
            )
            return job_matches[0]
    if fractional is not None:
        pos_matches = [
            item
            for item in relaxed_sites
            if (item_pos := _finite_triplet(item.get("fractional_position"))) is not None
            and _periodic_fractional_close(item_pos, fractional)
        ]
        if pos_matches:
            pos_matches.sort(
                key=lambda item: (
                    not bool(item.get("pinned")),
                    bool(str(item.get("stale_reason", "")).strip()),
                    str(item.get("id", "")),
                )
            )
            return pos_matches[0]
    return None


def _parse_contact_nnn(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    parsed = int_or_none(value)
    if parsed is None or not (1 <= parsed <= MAX_CONTACT_NEIGHBOURS):
        return None
    return parsed


def _parse_contact_rcont(value: object) -> float | None:
    parsed = _finite_float(value)
    if parsed is None or not (MIN_CONTACT_RADIUS_ANG <= parsed <= MAX_CONTACT_RADIUS_ANG):
        return None
    return round(parsed, CONTACT_RADIUS_DECIMALS)


def _magnetic_fields_become_durable_entities(
    manifest: dict[str, Any],
    entities: EntityPayloads,
    ui_state: dict[str, Any],
    *,
    reconcile_existing: bool = False,
    diverged_row_ids: set[str] | None = None,
) -> set[EntityKey]:
    """Schema 10 to 11: Magnetic Fields structures, samples, and rows become durable entities.

    Deduplicates ``manifest["magnetic_structure"]``,
    ``structure["properties"]["magnetic_structure"]``, and
    ``ui_state["magnetic_field_workspaces"][*]["magnetic_structure"]`` into
    ``entities/magnetic_structures/<id>.json``; deduplicates non-``none``
    demagnetizing samples from ``ui_state["magnetic_field_form"]`` and
    ``ui_state["magnetic_field_workspaces"]`` into
    ``entities/magnetic_samples/<id>.json``; and converts non-empty main-page
    forms (holding a selected site, a model, or owned results) and every
    identified workspace entry into ``entities/magnetic_field_rows/<id>.json``.
    Owned ``magnetic_field``, ``magnetic_dipolar_tensor``, and
    ``nuclear_relaxation`` result records and ``muon_polarisation`` simulation
    sources are re-associated to ``magnetic_field_row:<row.id>`` while keeping
    their record ids intact. Legacy ``ui_state`` keys remain readable for the
    Wave 3–4 bridge.

    The step is idempotent: running it again on its own output changes nothing.
    """

    changed: set[EntityKey] = set()
    state = ui_state if isinstance(ui_state, dict) else {}
    active_host_uuid = uuid_or_none(manifest.get("host_structure_id"))
    active_host_id = None if active_host_uuid is None else str(active_host_uuid)

    known_structure_ids: set[str] = set()
    structure_labels: dict[str, str] = {}
    for structure in entities.get("structures", []):
        if not isinstance(structure, dict):
            continue
        sid = uuid_or_none(structure.get("id"))
        if sid is None:
            continue
        sid_str = str(sid)
        known_structure_ids.add(sid_str)
        label = str(structure.get("label", "")).strip()
        if label:
            structure_labels[sid_str] = label

    created_base = datetime.now(UTC)
    timestamp_counter = 0

    def _next_timestamp() -> str:
        nonlocal timestamp_counter
        stamp = (created_base + timedelta(microseconds=timestamp_counter)).isoformat()
        timestamp_counter += 1
        return stamp

    # --- 1. Deduplicate SavedMagneticStructure entities ----------------------
    existing_mag_structs = entities.get("magnetic_structures", [])
    struct_dedup: dict[tuple[str | None, str], str] = {}
    taken_struct_names: dict[str | None, set[str]] = {}
    for item in existing_mag_structs:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        item_host = uuid_or_none(item.get("host_structure_id"))
        item_host_str = None if item_host is None else str(item_host)
        item_model = item.get("model")
        if isinstance(item_model, dict):
            struct_dedup[(item_host_str, _canonical_json(item_model))] = str(item["id"])
        item_name = str(item.get("name", "")).strip()
        if item_name:
            taken_struct_names.setdefault(item_host_str, set()).add(item_name.casefold())

    def _ensure_magnetic_structure(
        host_id_str: str | None, payload: object, preferred_name: str
    ) -> str | None:
        if not _nonempty_magnetic_structure(payload):
            return None
        assert isinstance(payload, dict)
        model_copy = copy.deepcopy(payload)
        key = (host_id_str, _canonical_json(model_copy))
        existing_id = struct_dedup.get(key)
        if existing_id is not None:
            return existing_id
        taken = taken_struct_names.setdefault(host_id_str, set())
        name = _unique_casefold_name(preferred_name, taken, fallback="Magnetic structure")
        entity_id = str(uuid4())
        entities.setdefault("magnetic_structures", []).append(
            {
                "id": entity_id,
                "name": name,
                "host_structure_id": host_id_str,
                "model": model_copy,
                "created_at": _next_timestamp(),
            }
        )
        struct_dedup[key] = entity_id
        changed.add(("magnetic_structures", entity_id))
        return entity_id

    manifest_struct_id: str | None = None
    manifest_ms = manifest.get("magnetic_structure")
    if _nonempty_magnetic_structure(manifest_ms):
        assert isinstance(manifest_ms, dict)
        preferred = _magnetic_structure_source_stem(manifest_ms) or "Magnetic structure"
        manifest_struct_id = _ensure_magnetic_structure(active_host_id, manifest_ms, preferred)

    host_prop_struct_ids: dict[str, str] = {}
    active_host_props: dict[str, Any] = {}
    for structure in entities.get("structures", []):
        if not isinstance(structure, dict):
            continue
        sid = uuid_or_none(structure.get("id"))
        if sid is None:
            continue
        sid_str = str(sid)
        props = structure.get("properties")
        if sid_str == active_host_id and isinstance(props, dict):
            active_host_props = props
        raw_ms = props.get("magnetic_structure") if isinstance(props, dict) else None
        if not _nonempty_magnetic_structure(raw_ms):
            continue
        assert isinstance(raw_ms, dict)
        stem = _magnetic_structure_source_stem(raw_ms)
        if stem:
            preferred = stem
        elif sid_str == active_host_id or not structure_labels.get(sid_str):
            preferred = "Magnetic structure"
        else:
            preferred = f"{structure_labels[sid_str]} magnetic structure"
        ensured_id = _ensure_magnetic_structure(sid_str, raw_ms, preferred)
        if ensured_id is not None:
            host_prop_struct_ids[sid_str] = ensured_id

    # --- 2. Deduplicate SavedSample entities ---------------------------------
    existing_samples = entities.get("magnetic_samples", [])
    sample_dedup: dict[tuple[str | None, str], str] = {}
    taken_sample_names: dict[str | None, set[str]] = {}
    for item in existing_samples:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        item_host = uuid_or_none(item.get("host_structure_id"))
        item_host_str = None if item_host is None else str(item_host)
        item_sample = item.get("sample")
        if isinstance(item_sample, dict):
            sample_dedup[(item_host_str, _canonical_json(item_sample))] = str(item["id"])
        item_name = str(item.get("name", "")).strip()
        if item_name:
            taken_sample_names.setdefault(item_host_str, set()).add(item_name.casefold())

    def _ensure_sample(host_id_str: str | None, form: Mapping[str, Any]) -> str | None:
        normalized = _normalize_legacy_sample_payload(form)
        if normalized is None:
            return None
        friendly_name, sample_payload = normalized
        key = (host_id_str, _canonical_json(sample_payload))
        existing_id = sample_dedup.get(key)
        if existing_id is not None:
            return existing_id
        taken = taken_sample_names.setdefault(host_id_str, set())
        name = _unique_casefold_name(friendly_name, taken, fallback="Sample")
        entity_id = str(uuid4())
        entities.setdefault("magnetic_samples", []).append(
            {
                "id": entity_id,
                "name": name,
                "host_structure_id": host_id_str,
                "sample": sample_payload,
                "created_at": _next_timestamp(),
            }
        )
        sample_dedup[key] = entity_id
        changed.add(("magnetic_samples", entity_id))
        return entity_id

    # --- 3. Convert forms and workspaces into MagneticFieldRow entities ------
    existing_rows = entities.get("magnetic_field_rows", [])
    existing_by_legacy_owner: dict[str, dict[str, Any]] = {}
    taken_row_labels: dict[str | None, set[str]] = {}
    existing_positions: list[int] = []
    for row in existing_rows:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        legacy_owner = str(row.get("legacy_owner", "")).strip()
        if legacy_owner:
            existing_by_legacy_owner[legacy_owner] = row
        row_host = uuid_or_none(row.get("host_structure_id"))
        row_host_str = None if row_host is None else str(row_host)
        row_label = str(row.get("label", "")).strip()
        if row_label:
            taken_row_labels.setdefault(row_host_str, set()).add(row_label.casefold())
        pos = row.get("position")
        if isinstance(pos, int) and not isinstance(pos, bool):
            existing_positions.append(pos)
    next_position = (max(existing_positions) + 1) if existing_positions else 0

    owned_result_owners: set[str] = set()
    for result in entities.get("results", []):
        if not isinstance(result, dict):
            continue
        result_type = result.get("result_type")
        data = result.get("data")
        owner = str(data.get("owner", "")).strip() if isinstance(data, dict) else ""
        if not owner:
            continue
        if result_type in _MAGNETIC_FIELD_OWNED_RESULT_TYPES or (
            result_type == "muon_polarisation" and not owner.startswith("polarisation:")
        ):
            owned_result_owners.add(owner)

    stopping_sites = entities.get("stopping_sites", [])
    stopping_sites_by_id = {
        str(site["id"]): site
        for site in stopping_sites
        if isinstance(site, dict) and site.get("id")
    }

    def _resolve_row_fields(
        form: Mapping[str, Any],
        magnetic_structure_id: str | None,
    ) -> dict[str, Any]:
        sample_id = _ensure_sample(active_host_id, form)
        raw_site = form.get("selected_muon_site")
        site_dict = raw_site if isinstance(raw_site, Mapping) else {}
        matched_stopping = (
            _match_stopping_site_payload(site_dict, stopping_sites, host_id_str=active_host_id)
            if site_dict
            else None
        )
        stopping_site_id: str | None = None
        manual_position: list[float] | None = None
        include_distortion = False
        if matched_stopping is not None:
            stopping_site_id = str(matched_stopping["id"])
            if (
                site_dict.get("include_distortion") is True
                and matched_stopping.get("origin_kind") in _RELAXED_STOPPING_ORIGINS
            ):
                dist_id = uuid_or_none(site_dict.get("distortion_structure_id"))
                if dist_id is not None and str(dist_id) in known_structure_ids:
                    include_distortion = True
        else:
            pos = _finite_triplet(site_dict.get("fractional_position")) if site_dict else None
            if pos is not None:
                manual_position = list(pos)

        raw_coupling = _finite_float(form.get("hyperfine_coupling"))
        coupling = 0.0 if raw_coupling is None else raw_coupling
        unit = canonical_contact_coupling_unit(form.get("hyperfine_coupling_unit"), strict=False)
        raw_equiv = form.get("include_equivalent_sites")
        include_equivalent_sites = raw_equiv if isinstance(raw_equiv, bool) else True
        use_measured = form.get("use_measured_magnetization") is True
        measured = _finite_triplet(form.get("measured_magnetization"))
        raw_tensor_selector = form.get("dipolar_tensor_selector")
        tensor_selector = (
            copy.deepcopy(dict(raw_tensor_selector))
            if isinstance(raw_tensor_selector, Mapping)
            else {}
        )
        raw_nuclear_options = form.get("nuclear_relaxation_options")
        nuclear_options = (
            copy.deepcopy(dict(raw_nuclear_options))
            if isinstance(raw_nuclear_options, Mapping)
            else {}
        )
        return {
            "stopping_site_id": stopping_site_id,
            "manual_fractional_position": manual_position,
            "magnetic_structure_id": magnetic_structure_id,
            "sample_id": sample_id,
            "include_equivalent_sites": include_equivalent_sites,
            "include_distortion": include_distortion,
            "contact_coupling": coupling,
            "contact_coupling_unit": unit,
            "contact_nnn": _parse_contact_nnn(form.get("contact_nnn")),
            "contact_rcont": _parse_contact_rcont(form.get("contact_rcont")),
            "use_measured_magnetization": use_measured,
            "measured_magnetization": None if measured is None else list(measured),
            "dipolar_tensor_selector": tensor_selector,
            "nuclear_relaxation_options": nuclear_options,
        }

    def _site_matches_existing(
        existing_row: Mapping[str, Any], resolved: Mapping[str, Any]
    ) -> bool:
        if existing_row.get("stopping_site_id") == resolved["stopping_site_id"] and (
            existing_row.get("manual_fractional_position") == resolved["manual_fractional_position"]
        ):
            return True
        existing_sid = existing_row.get("stopping_site_id")
        resolved_pos = resolved["manual_fractional_position"]
        if (
            resolved["stopping_site_id"] is None
            and isinstance(existing_sid, str)
            and existing_sid in stopping_sites_by_id
            and isinstance(resolved_pos, list)
            and len(resolved_pos) == 3
        ):
            site_pos = _finite_triplet(
                stopping_sites_by_id[existing_sid].get("fractional_position")
            )
            if site_pos is not None and all(
                abs(a - b) <= 1e-4 for a, b in zip(site_pos, resolved_pos, strict=True)
            ):
                return True
        return False

    def _reconcile_existing_row(
        existing_row: dict[str, Any],
        *,
        preferred_label: str,
        form: Mapping[str, Any],
        magnetic_structure_id: str | None,
        has_explicit_form: bool,
        has_explicit_structure: bool,
    ) -> None:
        if not (has_explicit_form or has_explicit_structure or preferred_label):
            return
        row_id = str(existing_row.get("id", ""))
        if not row_id:
            return
        resolved = _resolve_row_fields(form, magnetic_structure_id)
        row_changed = False
        inputs_diverged = False

        if has_explicit_form:
            if not _site_matches_existing(existing_row, resolved):
                existing_row["stopping_site_id"] = resolved["stopping_site_id"]
                existing_row["manual_fractional_position"] = resolved["manual_fractional_position"]
                row_changed = True
                inputs_diverged = True
            for key in (
                "sample_id",
                "include_equivalent_sites",
                "include_distortion",
                "contact_coupling",
                "contact_coupling_unit",
                "contact_nnn",
                "contact_rcont",
                "use_measured_magnetization",
                "measured_magnetization",
            ):
                if existing_row.get(key) != resolved[key]:
                    existing_row[key] = resolved[key]
                    row_changed = True
                    inputs_diverged = True
            for sec_key in ("dipolar_tensor_selector", "nuclear_relaxation_options"):
                if resolved[sec_key] and existing_row.get(sec_key) != resolved[sec_key]:
                    existing_row[sec_key] = resolved[sec_key]
                    row_changed = True

        if has_explicit_structure and (
            existing_row.get("magnetic_structure_id") != resolved["magnetic_structure_id"]
        ):
            existing_row["magnetic_structure_id"] = resolved["magnetic_structure_id"]
            row_changed = True
            inputs_diverged = True

        if preferred_label and existing_row.get("label") != preferred_label:
            taken = taken_row_labels.setdefault(active_host_id, set())
            old_label = str(existing_row.get("label", "")).strip()
            if old_label:
                taken.discard(old_label.casefold())
            existing_row["label"] = _unique_casefold_name(
                preferred_label, taken, fallback="Magnetic fields"
            )
            row_changed = True

        if inputs_diverged:
            if existing_row.get("calculated_fingerprint") is not None:
                existing_row["calculated_fingerprint"] = None
            if diverged_row_ids is not None:
                diverged_row_ids.add(row_id)
            row_changed = True

        if row_changed:
            changed.add(("magnetic_field_rows", row_id))

    def _build_row_payload(
        *,
        legacy_owner: str,
        preferred_label: str,
        form: Mapping[str, Any],
        magnetic_structure_id: str | None,
    ) -> dict[str, Any]:
        nonlocal next_position
        resolved = _resolve_row_fields(form, magnetic_structure_id)
        raw_site = form.get("selected_muon_site")
        site_dict = raw_site if isinstance(raw_site, Mapping) else {}
        site_label = str(site_dict.get("label", "")).strip() if site_dict else ""
        taken = taken_row_labels.setdefault(active_host_id, set())
        label = _unique_casefold_name(
            preferred_label or site_label or "Magnetic fields",
            taken,
            fallback="Magnetic fields",
        )
        row_id = str(uuid4())
        position = next_position
        next_position += 1
        row_payload: dict[str, Any] = {
            "id": row_id,
            "label": label,
            "host_structure_id": active_host_id,
            "stopping_site_id": resolved["stopping_site_id"],
            "manual_fractional_position": resolved["manual_fractional_position"],
            "magnetic_structure_id": resolved["magnetic_structure_id"],
            "sample_id": resolved["sample_id"],
            "include_equivalent_sites": resolved["include_equivalent_sites"],
            "include_distortion": resolved["include_distortion"],
            "contact_coupling": resolved["contact_coupling"],
            "contact_coupling_unit": resolved["contact_coupling_unit"],
            "contact_nnn": resolved["contact_nnn"],
            "contact_rcont": resolved["contact_rcont"],
            "use_measured_magnetization": resolved["use_measured_magnetization"],
            "measured_magnetization": resolved["measured_magnetization"],
            "calculated_fingerprint": None,
            "last_error": "",
            "position": position,
            "legacy_owner": legacy_owner,
            "dipolar_tensor_selector": resolved["dipolar_tensor_selector"],
            "nuclear_relaxation_options": resolved["nuclear_relaxation_options"],
            "created_at": _next_timestamp(),
        }
        entities.setdefault("magnetic_field_rows", []).append(row_payload)
        existing_by_legacy_owner[legacy_owner] = row_payload
        changed.add(("magnetic_field_rows", row_id))
        return row_payload

    page_form = state.get(_MAGNETIC_FIELD_FORM_KEY)
    has_page_form = isinstance(page_form, dict)
    page_form_map: Mapping[str, Any] = page_form if has_page_form else {}
    raw_workspaces = state.get(_MAGNETIC_FIELD_WORKSPACES_KEY)
    has_workspaces = isinstance(raw_workspaces, list) and any(
        isinstance(ws, dict) and str(ws.get("id", "")).strip() for ws in raw_workspaces
    )
    has_page_results = _MAGNETIC_FIELD_PAGE_OWNER in owned_result_owners

    # Resolve the page's effective magnetic structure using exact legacy magnetic_model_for_host
    # precedence, independently of collecting saved structures above.
    page_struct_id: str | None = None
    active_host_ms = active_host_props.get("magnetic_structure") if active_host_props else None

    def _ensure_host_scalar_spins() -> str | None:
        if not (has_page_form or has_page_results or has_workspaces):
            return None
        spin_payload = _host_scalar_spins_payload(active_host_props)
        if spin_payload is None:
            return None
        host_label = structure_labels.get(active_host_id or "", "")
        preferred = f"{host_label} spins" if host_label else "Host spins"
        return _ensure_magnetic_structure(active_host_id, spin_payload, preferred)

    if isinstance(manifest_ms, dict):
        if _is_built_model_payload(manifest_ms):
            page_struct_id = manifest_struct_id
        elif _nonempty_magnetic_structure(manifest_ms):
            page_struct_id = manifest_struct_id
        else:
            # Explicit non-built empty spin record (e.g. {"moments": []}) overrides any built
            # host.properties["magnetic_structure"]: legacy falls back only to host spin records.
            if (
                active_host_id is not None
                and isinstance(active_host_ms, dict)
                and not _is_built_model_payload(active_host_ms)
                and _nonempty_magnetic_structure(active_host_ms)
            ):
                page_struct_id = host_prop_struct_ids.get(active_host_id)
            else:
                page_struct_id = _ensure_host_scalar_spins()
    else:
        if _is_built_model_payload(active_host_ms):
            page_struct_id = (
                host_prop_struct_ids.get(active_host_id) if active_host_id is not None else None
            )
        elif active_host_id is not None and _nonempty_magnetic_structure(active_host_ms):
            page_struct_id = host_prop_struct_ids.get(active_host_id)
        else:
            page_struct_id = _ensure_host_scalar_spins()

    if has_page_form:
        # Migrate configured page sample independently of whether a calculation row is needed.
        _ensure_sample(active_host_id, page_form_map)
    if _MAGNETIC_FIELD_PAGE_OWNER not in existing_by_legacy_owner:
        raw_site = page_form_map.get("selected_muon_site")
        has_site = (
            isinstance(raw_site, Mapping)
            and _finite_triplet(raw_site.get("fractional_position")) is not None
        )
        if has_site or has_page_results or (has_page_form and page_struct_id is not None):
            site_label = (
                str(raw_site.get("label", "")).strip() if isinstance(raw_site, Mapping) else ""
            )
            _build_row_payload(
                legacy_owner=_MAGNETIC_FIELD_PAGE_OWNER,
                preferred_label=site_label or "Magnetic fields",
                form=page_form_map,
                magnetic_structure_id=page_struct_id,
            )
    elif reconcile_existing and (has_page_form or page_struct_id is not None):
        _reconcile_existing_row(
            existing_by_legacy_owner[_MAGNETIC_FIELD_PAGE_OWNER],
            preferred_label="",
            form=page_form_map,
            magnetic_structure_id=page_struct_id,
            has_explicit_form=has_page_form and bool(page_form_map),
            has_explicit_structure=page_struct_id is not None or isinstance(manifest_ms, dict),
        )

    if isinstance(raw_workspaces, list):
        for workspace in raw_workspaces:
            if not isinstance(workspace, dict):
                continue
            ws_id = str(workspace.get("id", "")).strip()
            if not ws_id:
                continue
            ws_title = str(workspace.get("title", "")).strip()
            ws_ms = workspace.get("magnetic_structure")
            has_ws_ms = False
            if _nonempty_magnetic_structure(ws_ms):
                assert isinstance(ws_ms, dict)
                preferred_ms = (
                    ws_title or _magnetic_structure_source_stem(ws_ms) or "Magnetic structure"
                )
                ws_struct_id = _ensure_magnetic_structure(active_host_id, ws_ms, preferred_ms)
                has_ws_ms = True
            elif isinstance(ws_ms, dict) and isinstance(ws_ms.get("components"), list):
                # Explicitly cleared built model: preserve unassigned instead of inheriting page model.
                ws_struct_id = None
                has_ws_ms = True
            else:
                ws_struct_id = page_struct_id
            ws_form = workspace.get("form")
            form_map = ws_form if isinstance(ws_form, Mapping) else {}
            if ws_id in existing_by_legacy_owner:
                if reconcile_existing:
                    _reconcile_existing_row(
                        existing_by_legacy_owner[ws_id],
                        preferred_label=ws_title,
                        form=form_map,
                        magnetic_structure_id=ws_struct_id,
                        has_explicit_form=isinstance(ws_form, Mapping) and bool(form_map),
                        has_explicit_structure=has_ws_ms or page_struct_id is not None,
                    )
                continue
            _build_row_payload(
                legacy_owner=ws_id,
                preferred_label=ws_title,
                form=form_map,
                magnetic_structure_id=ws_struct_id,
            )

    # --- 4. Re-associate Result records, Polarisation sources, and Polarisation form --
    owner_remap = {
        legacy_owner: f"{MAGNETIC_FIELD_ROW_OWNER_PREFIX}{row['id']}"
        for legacy_owner, row in existing_by_legacy_owner.items()
        if legacy_owner and row.get("id")
    }
    if owner_remap:
        remapped_owner_types: set[tuple[str, str]] = set()
        for result in entities.get("results", []):
            if not isinstance(result, dict):
                continue
            data = result.get("data")
            if not isinstance(data, dict):
                continue
            result_type = result.get("result_type")
            if result_type in _MAGNETIC_FIELD_OWNED_RESULT_TYPES:
                owner = str(data.get("owner", "")).strip()
                if owner in owner_remap:
                    remapped_owner_types.add((owner_remap[owner], str(result_type)))

        superseded_ids: set[str] = set()
        if remapped_owner_types:
            for result in entities.get("results", []):
                if not isinstance(result, dict):
                    continue
                data = result.get("data")
                if not isinstance(data, dict):
                    continue
                result_type = str(result.get("result_type", ""))
                owner = str(data.get("owner", "")).strip()
                if (owner, result_type) in remapped_owner_types and result.get("id"):
                    superseded_ids.add(str(result["id"]))
        if superseded_ids:
            entities["results"] = [
                result
                for result in entities.get("results", [])
                if not (isinstance(result, dict) and str(result.get("id")) in superseded_ids)
            ]
            for old_result_id in superseded_ids:
                changed.add(("results", old_result_id))

        for result in entities.get("results", []):
            if not isinstance(result, dict):
                continue
            data = result.get("data")
            if not isinstance(data, dict):
                continue
            result_type = result.get("result_type")
            result_changed = False
            if result_type in _MAGNETIC_FIELD_OWNED_RESULT_TYPES:
                owner = str(data.get("owner", "")).strip()
                if owner in owner_remap:
                    data["owner"] = owner_remap[owner]
                    result_changed = True
            elif result_type == "muon_polarisation":
                owner = str(data.get("owner", "")).strip()
                if owner in owner_remap:
                    data["owner"] = owner_remap[owner]
                    result_changed = True
                sources = data.get("sources")
                if isinstance(sources, list):
                    for source in sources:
                        if not isinstance(source, dict):
                            continue
                        src_owner = str(source.get("owner", "")).strip()
                        if src_owner in owner_remap:
                            source["owner"] = owner_remap[src_owner]
                            result_changed = True
            if result_changed:
                changed.add(("results", str(result.get("id"))))

        pol_form = state.get("polarisation_form")
        if isinstance(pol_form, dict):
            pol_sources = pol_form.get("sources")
            if isinstance(pol_sources, list):
                pol_changed = False
                for source in pol_sources:
                    if not isinstance(source, dict):
                        continue
                    src_owner = str(source.get("owner", "")).strip()
                    if src_owner in owner_remap:
                        source["owner"] = owner_remap[src_owner]
                        pol_changed = True
                if pol_changed:
                    changed.add(UI_STATE_KEY)

    return changed


def move_magnetic_fields_to_durable_entities(
    manifest: dict[str, Any],
    entities: EntityPayloads,
    ui_state: dict[str, Any],
    *,
    diverged_row_ids: set[str] | None = None,
) -> set[EntityKey]:
    """Move legacy Magnetic Fields form/workspace state out of ``ui_state``, in place.

    Projects saved at schema 11 before the Magnetic Fields cutover still keep
    ``ui_state["magnetic_field_form"]`` and ``ui_state["magnetic_field_workspaces"]``
    alongside legacy owned result records, and may also already carry durable
    ``magnetic_field_rows`` created on an earlier Wave 3/4 load. This reconciles
    those rows with the latest legacy edits (recording any diverged row IDs in
    ``diverged_row_ids`` so post-load finalization does not stamp a stale
    fingerprint) and converts any unmigrated forms/workspaces before retired
    keys are stripped.
    """

    if not isinstance(ui_state, dict) or not any(
        key in ui_state for key in DEFERRED_MAGNETIC_FIELD_UI_STATE_KEYS
    ):
        return set()
    return _magnetic_fields_become_durable_entities(
        manifest,
        entities,
        ui_state,
        reconcile_existing=True,
        diverged_row_ids=diverged_row_ids,
    )


def _entities_step(
    step: Callable[[EntityPayloads, dict[str, Any]], set[EntityKey]],
) -> MigrationStep:
    def _wrapped(
        _manifest: dict[str, Any], entities: EntityPayloads, ui_state: dict[str, Any]
    ) -> set[EntityKey]:
        return step(entities, ui_state)

    return _wrapped


_MIGRATIONS: dict[int, MigrationStep] = {
    1: _entities_step(_sweep_values_replace_cutoff_energies),
    2: _entities_step(_site_positions_split_initial_and_relaxed),
    3: _entities_step(_magnetic_field_results_become_results),
    4: _entities_step(_dipolar_tensors_convert_to_tesla_per_mu_b),
    5: _entities_step(_relaxed_structure_spins_are_read_from_job_files),
    6: _entities_step(_job_states_collapse_to_four),
    7: _entities_step(_uep_batch_searches_become_results),
    8: _analysis_workspaces_and_summary_become_durable,
    9: _summary_pins_name_their_analysis,
    10: _magnetic_fields_become_durable_entities,
}
"""The step that upgrades payloads saved at each version to the next one."""
